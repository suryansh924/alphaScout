"""NSE bhavcopy: the survivorship-free daily tape.

The bhavcopy is the exchange's own end-of-day record of every security that
actually traded that day. Ingesting one file per trading day therefore gives a
panel that contains delisted names as they existed -- survivorship-free by
construction, not by correction. Measured on this data: 51% of the symbols
trading on 2011-01-03 no longer trade in 2024, and all of them are retained.

Two archive formats, split at mid-2024:

  <= 2024-06  /content/historical/EQUITIES/2011/JAN/cm03JAN2011bhav.csv.zip
              SYMBOL SERIES OPEN HIGH LOW CLOSE LAST PREVCLOSE TOTTRDQTY TOTTRDVAL
  >= 2024-07  /content/cm/BhavCopy_NSE_CM_0_0_0_20241001_F_0000.csv.zip
              TckrSymb SctySrs ... PrvsClsgPric TtlTradgVol TtlTrfVal ISIN

Both are fetched; the old one carries no ISIN.

TtlTrfVal is the one field that saves real work: traded value in rupees
directly, so the liquidity filter needs no split-factor rebuild.

PrvsClsgPric is NOT what it looks like. It is the previous session's traded
close, RAW -- NSE does not restate it on an ex-date. RELIANCE closes 1645.40 on
2017-09-06 and 818.10 on 2017-09-07, its 1:1 bonus ex-date, and the file's
prev_close on that row is 1645.40. Building returns from it would print -50.3%
for a day on which a holder lost nothing. The corporate-action adjustment is
therefore ours to do; see corpactions.py, which sources it and verifies every
ratio against the jump the market actually printed.

What prev_close IS good for is identity: on the first day a renamed ticker
trades, NSE carries the OLD ticker's last close into it, exact to the paisa.
continuity.py uses that to recover 16 renames NSE's own rename master never
recorded, including BURGERKING -> RBA and PHILIPCARB -> PCBL.

NSE throttles aggressively and answers 403 (not 429) when it does, which reads
like a permissions error. Requests are paced and backed off accordingly.
"""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

from alphascout.config import RAW

BHAV = RAW / "nse_bhav"
BHAV.mkdir(parents=True, exist_ok=True)

NEW_FORMAT_FROM = pd.Timestamp("2024-07-01")
BASE = "https://archives.nseindia.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://www.nseindia.com/",
    "Accept": "*/*",
}

# Normalised schema both formats are mapped onto.
OLD_MAP = {"SYMBOL": "symbol", "OPEN": "open", "HIGH": "high", "LOW": "low",
           "CLOSE": "close", "PREVCLOSE": "prev_close", "TOTTRDQTY": "volume",
           "TOTTRDVAL": "turnover"}
NEW_MAP = {"TckrSymb": "symbol", "ISIN": "isin", "OpnPric": "open", "HghPric": "high",
           "LwPric": "low", "ClsPric": "close", "PrvsClsgPric": "prev_close",
           "TtlTradgVol": "volume", "TtlTrfVal": "turnover"}


def url_for(d: pd.Timestamp) -> str:
    if d >= NEW_FORMAT_FROM:
        return f"{BASE}/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    mon = d.strftime("%b").upper()
    return (f"{BASE}/content/historical/EQUITIES/{d:%Y}/{mon}/"
            f"cm{d:%d}{mon}{d:%Y}bhav.csv.zip")


def cache_path(d: pd.Timestamp) -> Path:
    return BHAV / f"{d:%Y%m%d}.zip"


def holiday_path(d: pd.Timestamp) -> Path:
    """Sentinel so known non-trading days are never re-requested."""
    return BHAV / f"{d:%Y%m%d}.holiday"


def fetch_day(d: pd.Timestamp, session: requests.Session,
              pace: float = 2.5, max_retries: int = 5) -> str:
    """Download one day into the cache. Returns 'cached' | 'ok' | 'holiday' | 'fail'."""
    if cache_path(d).exists():
        return "cached"
    if holiday_path(d).exists():
        return "holiday"

    for attempt in range(max_retries):
        try:
            r = session.get(url_for(d), headers=HEADERS, timeout=60)
        except requests.RequestException:
            time.sleep(pace * (2 ** attempt))
            continue

        if r.status_code == 200 and len(r.content) > 1000:
            cache_path(d).write_bytes(r.content)
            time.sleep(pace)
            return "ok"
        if r.status_code == 404:
            holiday_path(d).touch()          # weekend / exchange holiday
            time.sleep(pace)
            return "holiday"
        # 403 here is throttling, not authorisation. Back off and retry.
        time.sleep(pace * (2 ** attempt) + 1)
    return "fail"


def parse_day(d: pd.Timestamp) -> pd.DataFrame:
    """Parse one cached bhavcopy into the normalised schema (EQ series only)."""
    p = cache_path(d)
    if not p.exists():
        return pd.DataFrame()
    try:
        z = zipfile.ZipFile(io.BytesIO(p.read_bytes()))
        df = pd.read_csv(z.open(z.namelist()[0]))
    except (zipfile.BadZipFile, pd.errors.ParserError):
        return pd.DataFrame()

    df.columns = [c.strip() for c in df.columns]
    if "TckrSymb" in df.columns:                       # new format
        df = df[df["SctySrs"] == "EQ"]
        out = df.rename(columns=NEW_MAP)[list(NEW_MAP.values())]
    elif "SYMBOL" in df.columns:                       # old format
        df = df[df["SERIES"].astype(str).str.strip() == "EQ"]
        out = df.rename(columns=OLD_MAP)[list(OLD_MAP.values())]
        out["isin"] = pd.NA
    else:
        return pd.DataFrame()

    out = out.copy()
    out["date"] = d
    out["symbol"] = out["symbol"].astype(str).str.strip()
    for c in ("open", "high", "low", "close", "prev_close", "volume", "turnover"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.dropna(subset=["close"])
