"""Permanent SQLite copy of every history-type JSON file (archive/history.db).

Some output/*.json files drop old records: news articles are replaced at each
refresh, alerts keep the last 200, Gemini checks the last 300 runs, Gemini
usage resets every day. Others only grow. This copies all of them into one
table each, so nothing is lost and everything can be queried.

The JSON files stay the app's working copies: the app still reads and writes
them as before. sync() only reads them, and adds or updates rows here.

- Each row keeps the whole original record in `data` (JSON), so a field
  added later is never lost; the other columns are for easy queries.
- Rows are never deleted. A trade or transaction that disappears from its
  JSON (edited or removed in the app) gets `removedAt` set instead.

Daily from app.py (_archive_sync). Run by hand, including the one-time
import of old side files:  venv/Scripts/python history_store.py
"""
import glob
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime

DB_PATH = os.path.join("archive", "history.db")


def _load(root, name):
    path = os.path.join(root, "output", name)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _list(root, name, key):
    d = _load(root, name)
    return (d or {}).get(key) or [] if isinstance(d, dict) else []


def _js(x):
    return None if x is None else json.dumps(x, ensure_ascii=False, sort_keys=True)


def _hash(*parts):
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


# ── Datasets ─────────────────────────────────────────────────────────────────
# Each: table, typed columns (name -> SQL type), key columns, rows(root) ->
# iterable of dicts, and mirror=group column when removals should be flagged.

def _news_rows(root):
    files = ["news.before_fallback.json", "news.json"] if FULL_IMPORT else ["news.json"]
    for name in files:
        for ticker, e in (_load(root, name) or {}).items():
            if not isinstance(e, dict):
                continue
            for kind in ("articles", "sevenDayItems", "todayItems"):
                for a in e.get(kind) or []:
                    if not isinstance(a, dict) or not a.get("title"):
                        continue
                    yield {"ticker": ticker, "id": _hash(ticker, a.get("url") or a.get("title")),
                           "title": a.get("title"), "provider": a.get("provider") or a.get("source"),
                           "pubDate": a.get("pubDate") or a.get("publishedAt") or a.get("time"),
                           "url": a.get("url") or a.get("link"), "summary": a.get("summary"),
                           "source": "news.json", "data": a}
    # Headlines Gemini was shown: older than news.json's 7 days.
    for run in _list(root, "news_check_history.json", "runs"):
        for t in run.get("tickers") or []:
            for h in t.get("headlines") or []:
                if h.get("title"):
                    yield {"ticker": t["ticker"], "id": _hash(t["ticker"], h.get("url") or h.get("title")),
                           "title": h["title"], "provider": h.get("provider"),
                           "pubDate": f"{run.get('date')} {h.get('time') or ''}".strip(),
                           "url": h.get("url"), "summary": None, "source": "news check", "data": h}


def _check_runs(root):
    for r in _list(root, "news_check_history.json", "runs"):
        yield {**{k: r.get(k) for k in ("runId", "runAt", "date", "trigger", "model", "window", "status", "error")},
               "geminiCalled": int(bool(r.get("geminiCalled"))), "tickers": len(r.get("tickers") or []),
               "counts": _js(r.get("counts")), "data": {k: v for k, v in r.items() if k != "tickers"}}


def _check_results(root):
    for r in _list(root, "news_check_history.json", "runs"):
        for t in r.get("tickers") or []:
            yield {"runId": r.get("runId"), "runAt": r.get("runAt"),
                   **{k: t.get(k) for k in ("ticker", "role", "newsCount", "state", "severity", "category", "reason", "confidence")},
                   "data": t}


def _alerts(root):
    for a in _list(root, "alerts.json", "alerts"):
        yield {**{k: a.get(k) for k in ("id", "at", "kind", "title", "message")}, "data": a}


ACCOUNTS = {"main": ("trades_ai.json", "trade_outcomes.json"), "reddit": ("trades_ai_reddit.json", "trade_outcomes_reddit.json"),
            "focused": ("trades_ai_focused.json", "trade_outcomes_focused.json"),
            "outlier": ("trades_ai_outlier.json", "trade_outcomes_outlier.json"), "manual": ("trades.json", None)}


def _outcomes(root):
    for acct, (_, name) in ACCOUNTS.items():
        seen = {}
        for o in _list(root, name, "outcomes") if name else []:
            f = o.get("factors") or {}
            base = (o.get("ticker"), o.get("buyDate"), o.get("sellDate"))
            seen[base] = seen.get(base, 0) + 1  # a sale logged twice (ONDS 2026-07-13) keeps both rows
            yield {"account": acct, "n": seen[base], **{k: o.get(k) for k in ("ticker", "buyDate", "sellDate", "daysHeld", "shares", "buyPrice",
                                                             "sellPrice", "gainLoss", "gainLossPct", "spyReturnPct",
                                                             "excessReturnPct", "trigger", "recVersion", "sellRecVersion")},
                   "bucket": f.get("bucket"), "reason": o.get("sellReason") or o.get("reason"), "data": o}


def _transactions(root):
    for acct, (name, _) in ACCOUNTS.items():
        seen = {}
        for t in _list(root, name, "transactions"):
            base = (t.get("date"), t.get("ticker"), t.get("action"), t.get("shares"), t.get("price"))
            seen[base] = seen.get(base, 0) + 1  # identical rows stay separate
            yield {"account": acct, "id": _hash(*base, seen[base]),
                   **{k: t.get(k) for k in ("date", "ticker", "action", "shares", "price", "amount", "balance", "composite", "bucket", "reason")},
                   "data": t}


def _account_values(root):
    for s in _list(root, "account_tracker.json", "snapshots"):
        yield {"account": "main", **{k: s.get(k) for k in ("date", "accountValue", "spyClose", "ndxClose")}, "data": s}


def _reviews(root):
    for kind, name in (("buy", "buy_reviews.json"), ("loss", "loss_reviews.json")):
        for r in _list(root, name, "reviews"):
            yield {"kind": kind, "key": r.get("key"), "ticker": r.get("ticker"),
                   "date": r.get("date") or r.get("sellDate"), "verdict": r.get("verdict") or r.get("cause"),
                   "reviewedAt": r.get("reviewedAt"), "data": r}


def _events(root):
    for e in _list(root, "corporate_events.json", "events"):
        yield {**{k: e.get(k) for k in ("type", "ticker", "detail", "firstSeen", "company", "acquirer", "kind")},
               "data": e}


def _reddit(root):
    for s in _list(root, "reddit_history.json", "snapshots"):
        for r in s.get("rows") or []:
            yield {"date": s.get("date"), "takenAt": s.get("takenAt"),
                   **{k: r.get(k) for k in ("rank", "ticker", "mentions", "mentions24hAgo", "upvotes")}, "data": r}


def _performance(root):
    for p in _list(root, "performance_analysis.json", "history"):
        yield {"date": p.get("date"), "generatedAt": p.get("generatedAt"), "data": p}


def _versions(root):
    for v in _list(root, "recommend_versions.json", "versions"):
        yield {**{k: v.get(k) for k in ("version", "date", "label")}, "data": v}


def _options(root):
    for path in sorted(glob.glob(os.path.join(root, "output", "options", "????-??-??.json"))):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        for ticker, x in (d.get("tickers") or {}).items():
            yield {"date": d.get("date") or os.path.basename(path)[:10], "ticker": ticker,
                   **{k: x.get(k) for k in ("callVolume", "putVolume", "callOpenInterest", "putOpenInterest",
                                            "putCallVolumeRatio", "putCallOIRatio", "atmIV", "spot")},
                   "unusual": len(x.get("unusual") or []), "capturedAt": d.get("capturedAt"), "data": x}


def _gemini(root):
    seen = {}
    for c in (_load(root, "gemini_usage.json") or {}).get("calls") or []:
        k = (c.get("at"), c.get("job"))
        seen[k] = seen.get(k, 0) + 1
        yield {"at": c.get("at"), "job": c.get("job"), "n": seen[k], "data": c}


def _funds(root):
    d = _load(root, "institutional_flows.json") or {}
    for fund, r in (d.get("funds") or {}).items():
        yield {"scannedAt": d.get("scannedAt"), "fund": fund, "filingDate": (r or {}).get("currentFilingDate"),
               "error": (r or {}).get("error") or (r or {}).get("scanError"), "data": r}


def _forecasts(root):
    for s in _list(root, "signal_forecasts.json", "snapshots"):
        for r in s.get("rows") or []:
            yield {"date": s.get("date"), **{k: r.get(k) for k in ("ticker", "bucket", "currentPrice", "forecastMid",
                                                                    "direction", "actualPrice")}, "data": r}


T, R, I = "TEXT", "REAL", "INTEGER"
DATASETS = [
    ("news_articles", {"ticker": T, "id": T, "title": T, "provider": T, "pubDate": T, "url": T, "summary": T, "source": T},
     ("ticker", "id"), _news_rows, None),
    ("news_check_runs", {"runId": T, "runAt": T, "date": T, "trigger": T, "model": T, "window": T, "status": T, "error": T,
                         "geminiCalled": I, "tickers": I, "counts": T}, ("runId",), _check_runs, None),
    ("news_check_results", {"runId": T, "runAt": T, "ticker": T, "role": T, "newsCount": I, "state": T, "severity": I,
                            "category": T, "reason": T, "confidence": T}, ("runId", "ticker"), _check_results, None),
    ("alerts", {"id": T, "at": T, "kind": T, "title": T, "message": T}, ("id",), _alerts, None),
    ("trade_outcomes", {"account": T, "n": I, "ticker": T, "buyDate": T, "sellDate": T, "daysHeld": R, "shares": R, "buyPrice": R,
                        "sellPrice": R, "gainLoss": R, "gainLossPct": R, "spyReturnPct": R, "excessReturnPct": R,
                        "trigger": T, "recVersion": I, "sellRecVersion": I, "bucket": T, "reason": T},
     ("account", "ticker", "buyDate", "sellDate", "n"), _outcomes, "account"),
    ("transactions", {"account": T, "id": T, "date": T, "ticker": T, "action": T, "shares": R, "price": R, "amount": R,
                      "balance": R, "composite": R, "bucket": T, "reason": T}, ("account", "id"), _transactions, "account"),
    ("account_values", {"account": T, "date": T, "accountValue": R, "spyClose": R, "ndxClose": R}, ("account", "date"),
     _account_values, None),
    ("ai_reviews", {"kind": T, "key": T, "ticker": T, "date": T, "verdict": T, "reviewedAt": T}, ("kind", "key"), _reviews, None),
    ("corporate_events", {"type": T, "ticker": T, "detail": T, "firstSeen": T, "company": T, "acquirer": T, "kind": T},
     ("type", "ticker", "detail", "firstSeen"), _events, None),
    ("reddit_mentions", {"date": T, "takenAt": T, "rank": I, "ticker": T, "mentions": I, "mentions24hAgo": I, "upvotes": I},
     ("date", "ticker"), _reddit, None),
    ("performance_daily", {"date": T, "generatedAt": T}, ("date",), _performance, None),
    ("recommend_versions", {"version": I, "date": T, "label": T}, ("version",), _versions, None),
    ("options_daily", {"date": T, "ticker": T, "callVolume": R, "putVolume": R, "callOpenInterest": R, "putOpenInterest": R,
                       "putCallVolumeRatio": R, "putCallOIRatio": R, "atmIV": R, "spot": R, "unusual": I, "capturedAt": T},
     ("date", "ticker"), _options, None),
    ("gemini_calls", {"at": T, "job": T, "n": I}, ("at", "job", "n"), _gemini, None),
    ("fund_scans", {"scannedAt": T, "fund": T, "filingDate": T, "error": T}, ("scannedAt", "fund"), _funds, None),
    ("signal_forecasts", {"date": T, "ticker": T, "bucket": T, "currentPrice": R, "forecastMid": R, "direction": T,
                          "actualPrice": R}, ("date", "ticker"), _forecasts, None),
]
LIGHT = ("alerts", "gemini_calls")  # cheap; also synced at every feed check
FULL_IMPORT = False  # True only for the one-time import of old side files


def _connect(root):
    os.makedirs(os.path.join(root, "archive"), exist_ok=True)
    return sqlite3.connect(os.path.join(root, DB_PATH), timeout=30)


def _ensure(con, table, cols, key):
    extra = {"data": T, "firstSeen_": T, "lastSeen_": T, "removedAt": T}
    con.execute(f"CREATE TABLE IF NOT EXISTS {table} ("
                + ", ".join(f'"{c}" {t}' for c, t in {**cols, **extra}.items())
                + f", PRIMARY KEY ({', '.join(key)}))")
    have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
    for c, t in {**cols, **extra}.items():
        if c not in have:
            con.execute(f'ALTER TABLE {table} ADD COLUMN "{c}" {t}')


def sync(root=".", only=None, now=None):
    """Copy every dataset (or `only` these tables) into the archive.
    Returns {table: rows seen}. One dataset failing doesn't stop the rest."""
    stamp = (now or datetime.now()).strftime("%Y-%m-%d %H:%M")
    done, errors = {}, {}
    with closing(_connect(root)) as con:
        for table, cols, key, rows_fn, mirror in DATASETS:
            if only and table not in only:
                continue
            try:
                with con:
                    _ensure(con, table, cols, key)
                    names = list(cols) + ["data"]
                    upd = ", ".join(f'"{c}" = excluded."{c}"' for c in names)
                    sql = (f'INSERT INTO {table} ({", ".join(chr(34) + c + chr(34) for c in names)}, firstSeen_, lastSeen_) '
                           f'VALUES ({", ".join("?" * (len(names) + 2))}) ON CONFLICT ({", ".join(key)}) DO UPDATE SET '
                           f'{upd}, lastSeen_ = excluded.lastSeen_, removedAt = NULL')
                    rows, keys = {}, set()
                    for r in rows_fn(root):
                        k = tuple(r.get(c) for c in key)
                        if any(v is None for v in k):
                            continue
                        rows[k] = r  # a later copy of the same record wins
                    con.executemany(sql, [[r.get(c) if c != "data" else _js(r.get("data")) for c in names] + [stamp, stamp]
                                          for r in rows.values()])
                    if mirror:  # flag rows of these groups that are no longer in their JSON
                        groups = {k[key.index(mirror)] for k in rows}
                        for g in groups:
                            live = {k for k in rows if k[key.index(mirror)] == g}
                            for old in con.execute(f"SELECT {', '.join(key)} FROM {table} WHERE {mirror} = ? AND removedAt IS NULL", (g,)).fetchall():
                                if tuple(old) not in live:
                                    con.execute(f"UPDATE {table} SET removedAt = ? WHERE " + " AND ".join(f"{c} = ?" for c in key),
                                                (stamp, *old))
                    done[table] = len(rows)
            except Exception as e:
                errors[table] = f"{type(e).__name__}: {e}"
    if errors:
        raise RuntimeError(f"history_store: {len(done)} tables synced, failed: {errors}")
    return done


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    FULL_IMPORT = True
    print(sync())
