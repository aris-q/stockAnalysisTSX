"""Permanent archive of the daily shadow snapshots (archive/history.db, SQLite).

output/shadow_candidates.json only keeps the last 45 days. Everything recorded
there is also kept here for good: one row per (date, ticker), plus the
fundamentals Identify ranks on, which the JSON never stored.

Lives in archive/, not output/, so the twice-daily backups (14 whole-directory
copies of output/) don't multiply it; it has its own weekly backup instead.

Query:  venv/Scripts/python -m sqlite3 archive/history.db "SELECT ..."
Import: venv/Scripts/python history_archive.py      (safe to run repeatedly)
"""
import glob
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta

ARCHIVE_DIR = "archive"
DB_PATH = os.path.join(ARCHIVE_DIR, "history.db")
DB_BACKUP_DIR = os.path.join(ARCHIVE_DIR, "backups")
DB_BACKUP_EVERY_DAYS = 7
DB_BACKUP_KEEP = 4

# Known at snapshot time. Never changed once stored (only filled if blank).
ROW_COLS = {
    "bucket": "TEXT", "outcome": "TEXT", "source": "TEXT",
    "composite": "REAL", "dreamScore": "REAL", "aiScore": "REAL",
    "rsi": "REAL", "volumeRatio": "REAL", "rangeExpansion": "REAL", "aboveMa50": "INTEGER",
    "dataCompleteness": "REAL", "atr14Pct": "REAL",
    "price": "REAL", "spyPrice": "REAL", "qqqPrice": "REAL", "recVersion": "INTEGER",
    "buySignal": "TEXT", "breakoutScore": "REAL",  # only in 2026-07/08 rows
}
# Only in dream.json at snapshot time (blank for days before this archive).
FUNDAMENTAL_COLS = {
    "revenueGrowth": "REAL", "grossMargin": "REAL", "marketCap": "REAL",
    "ma50": "REAL", "week52High": "REAL", "priceVs52wHigh": "REAL",
    "netCash": "REAL", "fcf": "REAL", "institutionalPct": "REAL",
    "insiderNet": "REAL", "shortFloat": "REAL",
    "sector": "TEXT", "industry": "TEXT", "lastScoredAt": "TEXT",
}
# Results, filled in later by the grading jobs; the newest value wins.
GRADE_COLS = {
    "fwd5": "REAL", "fwd10": "REAL", "fwd20": "REAL",
    "fwdReturnPct": "REAL", "fwdExcessPct": "REAL", "gradedAfterDays": "INTEGER",
    "maxDailyGainPct": "REAL", "maxDailyGainDate": "TEXT", "dailyCloses": "TEXT",
    "simStatus": "TEXT", "simExitDate": "TEXT", "simExitPrice": "REAL", "simTrigger": "TEXT",
    "simDaysHeld": "REAL", "simGainLossPct": "REAL", "simSpyReturnPct": "REAL", "simQqqReturnPct": "REAL",
    "aiScoreRebuilt": "REAL", "aiScoreRebuiltFor": "TEXT", "fwdHNoData": "INTEGER",
    "extra": "TEXT",  # JSON of any row field added later, so nothing is lost
}
COLS = {**ROW_COLS, **FUNDAMENTAL_COLS, **GRADE_COLS}
_HANDLED = set(COLS) | {"ticker", "fwdH"}


def _connect(timeout=30):
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=timeout)
    try:
        con.execute("CREATE TABLE IF NOT EXISTS shadow (date TEXT NOT NULL, ticker TEXT NOT NULL, "
                    + ", ".join(f"{c} {t}" for c, t in COLS.items()) + ", PRIMARY KEY (date, ticker))")
        con.execute("CREATE INDEX IF NOT EXISTS shadow_ticker ON shadow (ticker, date)")
        have = {r[1] for r in con.execute("PRAGMA table_info(shadow)")}
        for c, t in COLS.items():
            if c not in have:
                con.execute(f"ALTER TABLE shadow ADD COLUMN {c} {t}")
        con.commit()
    except Exception:
        con.close()
        raise
    return con


def fundamentals(candidate):
    """The archive-only fields from one dream.json candidate."""
    c = candidate or {}
    bd = c.get("breakdown") or {}
    out = {k: bd.get(k) for k in FUNDAMENTAL_COLS}
    for k in ("sector", "industry", "lastScoredAt"):
        out[k] = c.get(k)
    if out["marketCap"] is None:
        out["marketCap"] = c.get("marketCap")
    return out


def _values(date, row, fund):
    v = {**row, **(fund or {})}
    fh = row.get("fwdH") or {}
    for h in (5, 10, 20):
        v[f"fwd{h}"] = fh.get(str(h))
    extra = {k: x for k, x in row.items() if k not in _HANDLED and x is not None}
    v["extra"] = json.dumps(extra) if extra else None
    out = [date, row["ticker"]]
    for c in COLS:
        x = v.get(c)
        if isinstance(x, (list, dict)):
            x = json.dumps(x)
        elif isinstance(x, bool):
            x = int(x)
        out.append(x)
    return out


def save_rows(date, rows, funds=None, con=None):
    """Insert or update one day's rows. A blank never overwrites a stored
    value; snapshot-time fields keep the first value stored."""
    names = ["date", "ticker", *COLS]
    sets = ", ".join(f"{c} = COALESCE(excluded.{c}, shadow.{c})" if c in GRADE_COLS
                     else f"{c} = COALESCE(shadow.{c}, excluded.{c})" for c in COLS)
    sql = (f"INSERT INTO shadow ({', '.join(names)}) VALUES ({', '.join('?' * len(names))}) "
           f"ON CONFLICT (date, ticker) DO UPDATE SET {sets}")
    data = [_values(date, r, (funds or {}).get(r["ticker"])) for r in rows if r.get("ticker")]
    if con is not None:
        con.executemany(sql, data)
        return len(data)
    with closing(_connect()) as own, own:  # commits, or rolls back on error
        own.executemany(sql, data)
    return len(data)


def sync(snapshots):
    """Copy every snapshot still in the JSON: picks up grades filled in since,
    and any day whose own save failed."""
    n = 0
    with closing(_connect()) as con, con:
        for s in snapshots:
            n += save_rows(s["date"], s.get("rows", []), con=con)
    return n


def backup_if_due(now=None):
    """Weekly verified copy into archive/backups/. Returns its path, or None."""
    now = now or datetime.now()
    if not os.path.exists(DB_PATH):
        return None
    os.makedirs(DB_BACKUP_DIR, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(DB_BACKUP_DIR, "history_????????.db")))
    if existing:
        last = datetime.strptime(os.path.basename(existing[-1])[8:16], "%Y%m%d")
        if now - last < timedelta(days=DB_BACKUP_EVERY_DAYS):
            return None
    dest = os.path.join(DB_BACKUP_DIR, f"history_{now:%Y%m%d}.db")
    tmp = dest + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    with closing(sqlite3.connect(DB_PATH, timeout=30)) as src, closing(sqlite3.connect(tmp)) as dst:
        src.backup(dst)
        check = dst.execute("PRAGMA integrity_check").fetchone()[0]
    if check != "ok":
        os.remove(tmp)
        raise RuntimeError(f"archive backup failed integrity check: {check}")
    os.replace(tmp, dest)
    for old in sorted([*existing, dest])[:-DB_BACKUP_KEEP]:
        os.remove(old)
    return dest


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def import_existing():
    """One-time load of everything recorded before the archive existed."""
    current = _load("output/shadow_candidates.json")["snapshots"]
    sync(current)
    by_date = {s["date"]: s.get("rows", []) for s in current}
    side = "output/shadow_candidates.before_fixed_horizon.json"  # 2026-07-07..09-25
    if os.path.exists(side):
        older = [s for s in _load(side)["snapshots"] if s["date"] not in by_date]
        sync(older)
        print(f"side file: {len(older)} days not in the current file")
    # A backup taken before a day's snapshot holds the Dream scan that snapshot
    # used. Accept a ticker's fundamentals only if score and RSI match its row.
    recovered = {}
    for path in sorted(glob.glob("backups/*/output/dream.json")):
        stamp = os.path.basename(os.path.dirname(os.path.dirname(path)))
        day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
        targets = [d for d in sorted(by_date) if d > day or (d == day and stamp[9:] < "093000")][:1]
        if not targets:
            continue
        cands = {c["ticker"]: c for c in _load(path).get("candidates", [])}
        date, rows, funds = targets[0], by_date[targets[0]], {}
        for r in rows:
            c = cands.get(r["ticker"])
            if (c and r.get("dreamScore") is not None and c.get("score") == r["dreamScore"]
                    and (c.get("breakdown") or {}).get("rsi") == r.get("rsi")):
                funds[r["ticker"]] = fundamentals(c)
        save_rows(date, [r for r in rows if r["ticker"] in funds], funds)
        recovered.setdefault(date, set()).update(funds)
    for d, t in sorted(recovered.items()):
        print(f"fundamentals recovered {d}: {len(t)}/{len(by_date[d])}")
    with closing(_connect()) as con:
        print("archive:", con.execute("SELECT COUNT(*), COUNT(DISTINCT date), COUNT(DISTINCT ticker), "
                                      "MIN(date), MAX(date) FROM shadow").fetchone())


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    import_existing()
    print("backup:", backup_if_due())
