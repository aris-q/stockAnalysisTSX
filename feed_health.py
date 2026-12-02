"""Data-feed health: is each feed's DATA actually there and current?

Judges stored results, not job status. Jobs catch their own errors, so the
scheduler logged "ok" every day while all stock news was empty (2026-11-03 to
12-01) and while every 13F stock had dropped out of the scan (from 11-17).

check() only reads local files and never raises: a check that can't run is
itself reported as a problem. Each result:
  id, label, what   which feed, and what one load of it is
  status            ok | backup | bad | unknown
                    backup  = working, but on the second-choice source
                    unknown = nothing recorded yet, e.g. before the first run
  detail            one line for alerts
  at                when the load ran; None when the expected load is missing
  loaded, total     how many items arrived, of how many wanted (None = n/a)
  failed            names of the items that did not

record() keeps one row per load in archive/history.db (table feed_loads) and
stats() turns those rows into the DATA CHECK tab's numbers.

Backfill the history before 2026-12-01:  venv/Scripts/python feed_health.py
"""
import json
import os
import re
import sqlite3
import statistics
from contextlib import closing
from datetime import datetime, timedelta


try:  # faster JSON reading when installed (pip install orjson)
    import orjson as _orjson
except ImportError:
    _orjson = None

_FILE_CACHE = {}  # path -> ((mtime, size), parsed); checks only read, never change


def _read_json(path):
    st = os.stat(path)
    key = (st.st_mtime_ns, st.st_size)
    hit = _FILE_CACHE.get(path)
    if hit and hit[0] == key:
        return hit[1]
    with open(path, "rb") as f:
        raw = f.read()
    try:
        data = _orjson.loads(raw) if _orjson else json.loads(raw)
    except Exception:
        data = json.loads(raw)
    _FILE_CACHE[path] = (key, data)
    return data


class _Ctx:
    def __init__(self, root, now, holidays, early_closes):
        self.root, self.now = root, now
        self.holidays, self.early_closes = set(holidays or []), set(early_closes or [])

    def load(self, name):
        path = os.path.join(self.root, "output", name)
        if not os.path.exists(path):
            return None
        return _read_json(path)

    def db(self):
        """The archive, read-only; None until it holds daily snapshots."""
        path = os.path.join(self.root, "archive", "history.db")
        if not os.path.exists(path):
            return None
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name = 'shadow'").fetchone():
            con.close()
            return None
        return closing(con)

    def is_market_day(self, d):
        return d.weekday() < 5 and d.strftime("%Y-%m-%d") not in self.holidays

    def expected(self, hhmm, skip_early_close=False):
        """Newest market day whose `hhmm` job should be finished by now."""
        d = self.now
        for _ in range(15):
            day = d.strftime("%Y-%m-%d")
            if (self.is_market_day(d) and not (skip_early_close and day in self.early_closes)
                    and (d.date() < self.now.date() or self.now.strftime("%H:%M") >= hhmm)):
                return day
            d -= timedelta(days=1)
        return self.now.strftime("%Y-%m-%d")

    def stale(self, stamp, hhmm, skip_early_close=False):
        """The expected day, if `stamp` is older than it; else None."""
        want = self.expected(hhmm, skip_early_close)
        return want if not stamp or str(stamp)[:10] < want else None


def _r(status, detail, at=None, loaded=None, total=None, failed=()):
    return {"status": status, "detail": detail, "at": str(at)[:16] if at else None,
            "loaded": loaded, "total": total, "failed": [str(x) for x in failed]}


def _missed(stamp, want):
    return _r("bad", f"no load on {want}; last one {stamp or 'never'}")


def _news(c):
    st = c.load("news_feed_status.json")
    if st and c.stale(st.get("at"), "15:00"):
        return _missed(st.get("at"), c.stale(st.get("at"), "15:00"))
    if st and st.get("tickers", 0) >= 10:
        n, got = st["tickers"], st["withArticles"]
        detail, rest = f"{got} of {n} stocks returned articles", (st["at"], got, n, st.get("failed") or ())
        if got < n * 0.3:
            return _r("bad", detail + (f"; last error: {st['lastError']}" if st.get("lastError") else ""), *rest)
        if st.get("fromFeed", 0) == 0:
            return _r("backup", detail + f", all from Yahoo Search (main feed: {st.get('lastError') or 'empty'})", *rest)
        return _r("ok", detail, *rest)
    chk = c.load("news_check.json") or {}  # before the first refresh that records its own status
    rows = chk.get("tickers") or []
    if len(rows) >= 20:
        return _news_run(chk)
    return _r("unknown", "no news refresh recorded yet")


def _news_run(run):
    rows = run.get("tickers") or []
    got = [t["ticker"] for t in rows if t.get("newsCount")]
    return _r("ok" if got else "bad", f"{len(got)} of {len(rows)} stocks had a headline that day",
              run.get("runAt"), len(got), len(rows))


def _gemini(c):
    chk = c.load("news_check.json")
    if not chk:
        return _r("unknown", "no check recorded yet")
    if chk.get("status") != "error" and c.stale(chk.get("runAt"), "15:00"):
        return _missed(chk.get("runAt"), c.stale(chk.get("runAt"), "15:00"))
    return _gemini_run(chk)


def _gemini_run(run):
    if run.get("status") == "error":
        return _r("bad", f"check failed: {str(run.get('error'))[:150]}", run.get("runAt"), 0, 1)
    if not run.get("geminiCalled"):
        return _r("unknown", "Gemini not called in the last run", run.get("runAt"))
    return _r("ok", "check completed", run.get("runAt"), 1, 1)


def _funds(c):
    d = c.load("institutional_flows.json")
    if not d:
        return _r("unknown", "never scanned")
    funds = d.get("funds") or {}
    failed = [n for n, r in funds.items() if r and (r.get("error") or r.get("scanError"))]
    rows = len((d.get("summary") or {}).get("rows") or [])
    rest = (d.get("scannedAt"), len(funds) - len(failed), len(funds), failed)
    if not rows:
        return _r("bad", f"no 13F stocks at all; {len(failed)} funds failed", *rest)
    if failed:
        return _r("bad", f"{len(failed)} funds failed, old data kept", *rest)
    if (c.now - datetime.strptime(str(d.get("scannedAt"))[:10], "%Y-%m-%d")).days > 105:
        return _r("bad", "last scan is over a quarter old", None)
    return _r("ok", f"{rows} stocks from {len(funds)} funds", *rest)


def _universe(c):
    con = c.db()
    if con is None:
        return _r("unknown", "no archive yet")
    with con as db:
        days = [r[0] for r in db.execute(
            "SELECT date FROM shadow WHERE date <= ? GROUP BY date HAVING COUNT(*) >= 200 ORDER BY date DESC LIMIT 41",
            (c.now.strftime("%Y-%m-%d"),))]
        if len(days) < 6:
            return _r("unknown", "not enough history yet")
        counts = {}
        for d, s, n in db.execute("SELECT date, source, COUNT(*) FROM shadow WHERE source IS NOT NULL AND date IN "
                                  f"({','.join('?' * len(days))}) GROUP BY date, source", days):
            counts.setdefault(s, {})[d] = n
        rsi, growth, total = db.execute("SELECT COUNT(rsi), COUNT(revenueGrowth), COUNT(*) FROM shadow WHERE date = ?",
                                        (days[0],)).fetchone()
    bad = []
    for s, by in counts.items():
        # Upper quartile of up to 40 days, not a short median: a dead source
        # must not become "normal" after a week (13F was 0 from 2026-11-17).
        usual = statistics.quantiles([by.get(d, 0) for d in days[1:]], n=4)[2]
        now = by.get(days[0], 0)
        if (usual >= 20 and now < usual * 0.5) or (usual >= 5 and now == 0):
            bad.append(f"{s}: {now} stocks (usually {usual:g})")
    if rsi < total * 0.9:
        bad.append(f"RSI missing on {total - rsi} of {total} stocks")
    if days[0] >= "2026-11-20" and growth < total * 0.8:
        bad.append(f"revenue growth missing on {total - growth} of {total} stocks")
    n = len(counts)
    if bad:
        return _r("bad", "; ".join(bad), days[0], max(0, n - len(bad)), n, bad)
    return _r("ok", f"{total} stocks, all {n} sources normal", days[0], n, n)


def _usual_loaded(c, feed, last=10):
    """Median items loaded by a feed's recent successful loads, or None."""
    path = os.path.join(c.root, "archive", "history.db")
    if not os.path.exists(path):
        return None
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'feed_loads'").fetchone():
            return None
        vals = [r[0] for r in db.execute("SELECT loaded FROM feed_loads WHERE feed = ? AND status != 'bad' "
                                         "AND loaded IS NOT NULL AND at < ? ORDER BY at DESC LIMIT ?",
                                         (feed, c.now.strftime("%Y-%m-%d"), last))]
    return statistics.median(vals) if len(vals) >= 3 else None


def _dream(c):
    d = c.load("dream.json")
    if not d:
        return _r("unknown", "never scanned")
    want = c.stale(d.get("scannedAt"), "18:00", skip_early_close=True)
    if want:
        return _missed(d.get("scannedAt"), want)
    n, lost = len(d.get("candidates") or []), d.get("lastScanTroubleTickers") or []
    rest = (d.get("scannedAt"), n, n + len(lost), lost)
    # Compared with this app's own recent scans: the US scan has ~700 stocks,
    # the TSX scan ~225 (a fixed 400 marked every TSX scan as failed).
    usual = _usual_loaded(c, "dream")
    small = n < usual * 0.7 if usual else n < 100
    if small or len(lost) > (n + len(lost)) * 0.1:
        why = f" (usually {usual:g})" if small and usual else ""
        return _r("bad", f"{n} stocks scanned{why}, {len(lost)} failed", *rest)
    return _r("ok", f"{n} stocks scanned, {len(lost)} failed", *rest)


def _macro(c):
    d = c.load("macro.json")
    if not d:
        return _r("unknown", "never refreshed")
    if c.stale(d.get("fetchedAt"), "13:15"):
        return _missed(d.get("fetchedAt"), c.stale(d.get("fetchedAt"), "13:15"))
    ind = d.get("indicators") or {}
    gate = ("nonfarm_payrolls", "unemployment")
    blank = [k for k in {*ind, *gate} if not isinstance(ind.get(k), dict) or ind[k].get("value") is None]
    total = len({*ind, *gate})
    rest = (d.get("fetchedAt"), total - len(blank), total, sorted(blank))
    if blank:
        need = [k for k in blank if k in gate]
        return _r("bad", (f"macro gate has no data for {', '.join(need)}" if need else "some indicators have no value"), *rest)
    return _r("ok", f"{total} indicators", *rest)


def _headlines(c):
    d = c.load("macro.json")
    if not d:
        return _r("unknown", "never refreshed")
    if c.stale(d.get("fetchedAt"), "13:15"):
        return _missed(d.get("fetchedAt"), c.stale(d.get("fetchedAt"), "13:15"))
    n, err = len(d.get("headlines") or []), d.get("headlineError")
    return _r("ok" if n else "bad", f"{n} headlines" + (f" ({err})" if err and not n else ""), d.get("fetchedAt"), n)


def _prices(c):
    d = c.load("trade_ai_candidates.json")
    if not d or not d.get("identified"):
        return _r("unknown", "no shortlist yet")
    if c.stale(d.get("pricesRefreshedAt"), "15:15"):
        return _missed(d.get("pricesRefreshedAt"), c.stale(d.get("pricesRefreshedAt"), "15:15"))
    fails, n = d.get("lastPriceRefreshFailures") or [], len(d["identified"])
    n = max(n, len(fails))
    return _r("bad" if len(fails) > max(3, n * 0.2) else "ok", f"{n - len(fails)} of {n} shortlist prices",
              d.get("pricesRefreshedAt"), n - len(fails), n, fails)


def _options(c):
    folder = os.path.join(c.root, "output", "options")
    files = sorted(f for f in os.listdir(folder) if re.fullmatch(r"\d{4}-\d\d-\d\d\.json", f)) if os.path.isdir(folder) else []
    if not files:
        return _r("unknown", "no snapshot yet")
    day = files[-1][:10]
    if c.stale(day, "18:00", skip_early_close=True):
        return _missed(day, c.stale(day, "18:00", skip_early_close=True))
    size = os.path.getsize(os.path.join(folder, files[-1]))
    return _r("ok" if size > 1000 else "bad", f"snapshot {size / 1024:.0f} KB", day)


def _reddit(c):
    d = c.load("reddit_buzz.json")
    if not d:
        return _r("unknown", "never fetched")
    if c.stale(d.get("fetchedAt"), "15:15", skip_early_close=True):
        return _missed(d.get("fetchedAt"), c.stale(d.get("fetchedAt"), "15:15", skip_early_close=True))
    n = len(d.get("rows") or [])
    return _r("ok" if n else "bad", f"{n} stocks", d.get("fetchedAt"), n)


def _archive(c):
    con = c.db()
    snaps = (c.load("shadow_candidates.json") or {}).get("snapshots") or []
    if con is None or not snaps:
        return _r("unknown", "no archive yet")
    last, want = snaps[-1]["date"], len(snaps[-1]["rows"])
    with con as db:
        n = db.execute("SELECT COUNT(*) FROM shadow WHERE date = ?", (last,)).fetchone()[0]
    if c.stale(last, "16:15"):
        return _missed(last, c.stale(last, "16:15"))
    return _r("ok" if n >= want else "bad", f"{n} of {want} rows saved", last, n, want)


def _silent(c):
    con = c.db()
    if con is None:
        return _r("unknown", "no archive yet")
    with con as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'silent_picks'").fetchone():
            return _r("unknown", "not started")
        last, n = db.execute("SELECT MAX(date), COUNT(DISTINCT date) FROM silent_picks").fetchone()
        lists = db.execute("SELECT COUNT(DISTINCT list) FROM silent_picks WHERE date = ?", (last,)).fetchone()[0]
    if not last:
        return _r("unknown", "not started")
    if c.stale(last, "17:30"):
        return _missed(last, c.stale(last, "17:30"))
    return _r("ok" if lists >= 7 else "bad", f"day {n} of 60", last, lists, 7)


def _jobs(c):
    runs = (c.load("scheduler_state.json") or {}).get("lastRuns") or {}
    cutoff = (c.now - timedelta(days=4)).strftime("%Y-%m-%d")
    recent = {k: v for k, v in runs.items() if str(v.get("at"))[:10] >= cutoff}
    if not recent:
        return _r("unknown", "no job in the last 4 days")
    bad = [f"{k}: {v.get('note')}" for k, v in recent.items() if str(v.get("note", "")).startswith(("failed", "skipped"))]
    at = max(str(v.get("at")) for v in recent.values())
    return _r("bad" if bad else "ok", "; ".join(bad)[:300] or "no failed jobs", at, len(recent) - len(bad), len(recent), bad)


CHECKS = [
    ("news", "Stock news", "stocks that returned articles", _news),
    ("headlines", "Market headlines", "headlines", _headlines),
    ("gemini", "Gemini news check", "checks", _gemini),
    ("prices", "Shortlist prices", "stocks with a live price", _prices),
    ("dream", "Dream scan", "stocks scanned", _dream),
    ("universe", "Scan sources", "sources with a normal count", _universe),
    ("funds", "13F fund data", "funds", _funds),
    ("macro", "Macro data", "indicators", _macro),
    ("reddit", "Reddit data", "stocks", _reddit),
    ("options", "Options snapshot", "", _options),
    ("archive", "Archive", "rows saved", _archive),
    ("silent", "Silent test", "lists", _silent),
    ("jobs", "Scheduled jobs", "jobs in the last 4 days", _jobs)]


# Feeds the TSX app doesn't have (no 13F scan, no archive or silent test, and
# its snapshots don't record the source of each stock).
TSX_SKIP = ("funds", "universe", "archive", "silent")


def check(root=".", now=None, holidays=(), early_closes=(), skip=()):
    c = _Ctx(root, now or datetime.now(), holidays, early_closes)
    out = []
    for cid, label, what, fn in CHECKS:
        if cid in skip:
            continue
        try:
            res = fn(c)
        except Exception as e:
            res = _r("bad", f"check could not run: {type(e).__name__}: {e}")
        out.append({"id": cid, "label": label, "what": what, **res})
    return out


def changes(results, state, today):
    """(alerts, new_state). Alerts on every status change, then one reminder a
    day while a feed stays bad. `state` is {id: {"status", "since", "told"}}."""
    alerts, new = [], {}
    for r in results:
        old = (state or {}).get(r["id"]) or {"status": "ok", "since": today, "told": None}
        if r["status"] == "unknown":
            new[r["id"]] = old
            continue
        cur = {"status": r["status"], "since": today, "told": old.get("told")}
        if r["status"] == old["status"]:
            cur["since"] = old["since"]
        detail = r["detail"] + (f" ({r['at']})" if r.get("at") else "")
        if r["status"] == "bad" and (old["status"] != "bad" or old.get("told") != today):
            again = f" (since {cur['since']})" if old["status"] == "bad" else ""
            alerts.append((f"❌ {r['label']}: not working{again}", detail, 4))
            cur["told"] = today
        elif r["status"] == "backup" and old["status"] != "backup":
            alerts.append((f"⚠ {r['label']}: on its backup source", detail, 3))
        elif r["status"] == "ok" and old["status"] != "ok":
            alerts.append((f"✅ {r['label']}: working again", detail, 3))
        new[r["id"]] = cur
    return alerts, new


# ── History ─────────────────────────────────────────────────────────────────

def _db(root="."):
    os.makedirs(os.path.join(root, "archive"), exist_ok=True)
    con = sqlite3.connect(os.path.join(root, "archive", "history.db"), timeout=10)
    con.execute("""CREATE TABLE IF NOT EXISTS feed_loads (
        feed TEXT NOT NULL, at TEXT NOT NULL, status TEXT NOT NULL,
        loaded INTEGER, total INTEGER, failed TEXT, detail TEXT, PRIMARY KEY (feed, at))""")
    return con


def _save(con, feed, r, keep_existing=False):
    con.execute("INSERT INTO feed_loads VALUES (?,?,?,?,?,?,?) ON CONFLICT (feed, at) DO "
                + ("NOTHING" if keep_existing else
                   "UPDATE SET status = excluded.status, loaded = excluded.loaded, total = excluded.total, "
                   "failed = excluded.failed, detail = excluded.detail"),
                (feed, r["at"], r["status"], r["loaded"], r["total"],
                 json.dumps(r["failed"]) if r["failed"] else None, r["detail"]))


def record(results, now, root="."):
    """One row per load. A load is identified by the time it ran, so checking
    again later adds nothing; a load that never came gets its own row."""
    with closing(_db(root)) as con, con:
        for r in results:
            if r["status"] == "unknown":
                continue
            at = r["at"]
            if not at:
                m = re.match(r"no load on (\d{4}-\d\d-\d\d)", r["detail"])
                at = (m.group(1) if m else now.strftime("%Y-%m-%d")) + " missed"
            _save(con, r["id"], {**r, "at": at})


def stats(results, now, root=".", holidays=(), strip_days=30, runs_shown=40):
    """results plus, per feed: last good/failed load, success rates, a daily
    strip and the latest loads. "ok" and "backup" both count as success."""
    c = _Ctx(root, now, holidays, ())
    days, d = [], now
    while len(days) < strip_days:
        if c.is_market_day(d):
            days.append(d.strftime("%Y-%m-%d"))
        d -= timedelta(days=1)
    days.reverse()
    rows = {}
    if os.path.exists(os.path.join(root, "archive", "history.db")):
        with closing(_db(root)) as con:
            for feed, at, st, loaded, total, failed, detail in con.execute(
                    "SELECT feed, at, status, loaded, total, failed, detail FROM feed_loads ORDER BY at DESC"):
                rows.setdefault(feed, []).append({"at": at, "status": st, "loaded": loaded, "total": total,
                                                  "failed": json.loads(failed) if failed else [], "detail": detail})
    worst = {"ok": 0, "backup": 1, "bad": 2}
    out = []
    for r in results:
        mine = rows.get(r["id"], [])
        rate = {}
        for n in (7, strip_days):
            recent = [x for x in mine if x["at"][:10] >= days[-n]]
            rate[n] = {"loads": len(recent), "ok": sum(x["status"] != "bad" for x in recent)}
        strip = []
        for day in days:
            st = [x for x in mine if x["at"][:10] == day]
            top = max(st, key=lambda x: worst[x["status"]]) if st else None
            strip.append({"day": day, "status": top["status"] if top else None, "loads": len(st),
                          "failures": sum(x["status"] == "bad" for x in st), "detail": top["detail"] if top else None})
        out.append({**r, "lastGood": next((x["at"] for x in mine if x["status"] != "bad"), None),
                    "lastBad": next(({"at": x["at"], "detail": x["detail"]} for x in mine if x["status"] == "bad"), None),
                    "week": rate[7], "month": rate[strip_days], "strip": strip,
                    "runs": mine[:runs_shown], "runCount": len(mine), "firstRun": mine[-1]["at"] if mine else None})
    return out


def backfill(root="."):
    """Rebuild load history from what was stored or logged before 2026-12-01.
    Never overwrites a load recorded live. Feeds with no past record start empty."""
    made = {}
    with closing(_db(root)) as con, con:
        def add(feed, r):
            if r["status"] != "unknown" and r["at"]:
                _save(con, feed, r, keep_existing=True)
                made[feed] = made.get(feed, 0) + 1
        c = _Ctx(root, datetime.now(), (), ())
        for run in (c.load("news_check_history.json") or {}).get("runs", []):
            if len(run.get("tickers") or []) >= 20 and str(run["runAt"]) < "2026-12-01 15":
                add("news", _news_run(run))  # later runs record their own status
            add("gemini", _gemini_run(run))
        has_shadow = con.execute("SELECT 1 FROM sqlite_master WHERE name = 'shadow'").fetchone()
        dates = [r[0] for r in con.execute("SELECT date FROM shadow GROUP BY date HAVING COUNT(*) >= 200 ORDER BY date")] if has_shadow else []
        for day in dates[6:]:
            res = _universe(_Ctx(root, datetime.strptime(day, "%Y-%m-%d"), (), ()))
            add("universe", res)
        folder = os.path.join(root, "output", "options")
        for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
            if re.fullmatch(r"\d{4}-\d\d-\d\d\.json", f):
                size = os.path.getsize(os.path.join(folder, f))
                add("options", _r("ok" if size > 1000 else "bad", f"snapshot {size / 1024:.0f} KB", f[:10]))
        heads = None
        log_path = os.path.join(root, "logs", "app.log")
        with open(log_path if os.path.exists(log_path) else os.devnull, encoding="utf-8", errors="replace") as f:
            for line in f:
                at = line[:16]
                if "fallback headlines: " in line or "NewsAPI OK: " in line:
                    heads = int(re.search(r"(?:headlines|OK): (\d+)", line).group(1))
                    # Yahoo was the backup until 2026-12-01, when NewsAPI was dropped.
                    via_yahoo = "fallback" in line and line[:10] < "2026-12-01"
                elif "=== Macro Refresh Complete" in line:
                    if heads is not None:
                        add("headlines", _r("bad" if not heads else "backup" if via_yahoo else "ok",
                                            f"{heads} headlines" + (" from Yahoo" if heads and via_yahoo else ""), at, heads))
                    heads = None
                    add("macro", _r("ok", "refresh completed", at))
                elif "Macro refresh FAIL" in line:
                    add("macro", _r("bad", line.split("FAIL:")[-1].strip()[:150], at))
                elif "=== Institutional Scan Complete" in line:
                    m = re.search(r"(\d+) funds(?:, (\d+) failed)?", line)
                    n, lost = int(m.group(1)), int(m.group(2) or 0)
                    add("funds", _r("bad" if lost else "ok", f"{n - lost} of {n} funds", at, n - lost, n))
    return made


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print("loads added:", backfill())
