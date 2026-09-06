"""NSE corporate actions: the adjustment the bhavcopy does NOT do for you.

The bhavcopy's PrvsClsgPric is the previous session's traded close, RAW. It is
not restated on an ex-date. Measured: RELIANCE closes 1645.40 on 2017-09-06 and
818.10 on 2017-09-07, its 1:1 bonus ex-date, and the file's prev_close on that
row is 1645.40. Taking close/prev_close - 1 there prints a -50.3% return for a
day on which a holder lost nothing. INFY's 2014 bonus prints -51.1%.

So splits and bonuses must be adjusted from a real corporate-actions source, the
same way the US panel does it, and this module is that source. It reads NSE's
own corporate-actions record, converts each event into the price ratio it
implies, and -- because a free-text `subject` field is a weak thing to rest a
panel on -- VERIFIES every ratio against the price jump actually observed in the
bhavcopy before letting it into the panel.

Coverage of what the record contains:

  Bonus a:b            a new shares for every b held -> price ratio b / (a + b)
  Face value split     Rs X -> Rs Y                  -> price ratio Y / X
  Dividend Rs D        not a price adjustment; a cash leg for total return
  Rights, buybacks,    recorded and reported, NOT adjusted. A rights ratio needs
  schemes              the issue price, and a scheme needs the resulting entity;
                       both are unreliable in free text. They are surfaced in
                       `unexplained_jumps` so their size is known rather than
                       assumed away.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import requests

from alphascout.config import RAW

CA_DIR = RAW / "nse_corpactions"
CA_DIR.mkdir(parents=True, exist_ok=True)
CA_OUT = RAW / "nse_corpactions.parquet"

API = "https://www.nseindia.com/api/corporates-corporateActions"
LANDING = "https://www.nseindia.com/companies-listing/corporate-filings-actions"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": LANDING,
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
}

# A dividend above this share of price is a parse error, not a payout.
MAX_DIV_YIELD = 0.30
# A parsed ratio is accepted only if the observed ex-date move is within this
# multiplicative band of it. 1:1 bonus predicts 0.50; a real -8% market move on
# the same day lands at 0.46, which must still pass.
RATIO_TOL = 0.25


# ------------------------------------------------------------------ fetch
def _session() -> requests.Session:
    """NSE's API refuses a cold client; the landing page sets the cookie."""
    s = requests.Session()
    s.headers.update(HEADERS)
    s.get(LANDING, timeout=45)
    return s


def fetch_year(year: int, s: requests.Session | None = None,
               refresh: bool = False) -> list[dict]:
    dest = CA_DIR / f"{year}.json"
    if dest.exists() and not refresh:
        return json.loads(dest.read_text())
    s = s or _session()
    r = s.get(API, timeout=120, params={"index": "equities",
                                        "from_date": f"01-01-{year}",
                                        "to_date": f"31-12-{year}"})
    r.raise_for_status()
    rows = r.json()
    dest.write_text(json.dumps(rows))
    return rows


def fetch_all(start_year: int, end_year: int, refresh: bool = False) -> pd.DataFrame:
    s = _session()
    frames = []
    for y in range(start_year, end_year + 1):
        rows = fetch_year(y, s, refresh)
        print(f"  {y}: {len(rows):,} actions")
        frames.append(pd.DataFrame(rows))
    df = pd.concat(frames, ignore_index=True)
    df["ex_date"] = pd.to_datetime(df["exDate"], format="%d-%b-%Y", errors="coerce")
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df["subject"] = df["subject"].astype(str).str.strip()
    keep = ["symbol", "isin", "ex_date", "subject", "series", "faceVal", "comp"]
    return df[df["ex_date"].notna()][keep].drop_duplicates()


# ------------------------------------------------------------------ parse
# NSE's `subject` is hand-typed and inconsistent, and the variants are not
# cosmetic -- each unmatched spelling is a large-cap price break left in the
# panel. All of these are in the record and all of them must parse:
#   "Face Value Split From Rs.10/- To Rs.5/-"      ONGC 2011
#   "Fv Splt Frm Rs 10 To Re 1"                    JSWSTEEL 2017
#   "Face Value Split Rs 10 To Rs 2"               (no "from" at all)
#   "Bonus Shares In The Ratio Of 1:2"
# A consolidation is the same event with the ratio inverted, so it shares the
# pattern. `from` is optional; the two amounts and the "to" between them are the
# part that is always present.
_BONUS = re.compile(r"bonus[^0-9]{0,40}?(\d+)\s*[:/]\s*(\d+)", re.IGNORECASE)
_SPLIT = re.compile(
    r"(?:f(?:ace)?\s*v(?:alue)?\s*spl[ei]?tt?|sub[\s-]*division|consolidation)"
    r"[^0-9]{0,40}?(?:rs\.?|re\.?|inr)?\s*([\d.]+)\s*(?:/-)?[^0-9]{0,20}?"
    r"\bto\b\s*(?:rs\.?|re\.?|inr)?\s*([\d.]+)",
    re.IGNORECASE | re.DOTALL)
_DIV = re.compile(r"dividend[^0-9]{0,40}?(?:rs\.?|re\.?|inr)\s*([\d.]+)", re.IGNORECASE)
_RIGHTS = re.compile(r"\brights\b", re.IGNORECASE)


def _num(x: str) -> float:
    """Free text carries bare '.' and '1.2.3'; a bad number is no number."""
    try:
        return float(x)
    except ValueError:
        return float("nan")


def parse_subject(subject: str) -> list[tuple[str, float]]:
    """Free text -> [(kind, value)]. One subject can carry several legs.

    value is a PRICE RATIO for bonus/split (expected close_ex / close_prev
    absent any market move) and a rupee amount for a dividend.
    """
    out: list[tuple[str, float]] = []
    for a, b in _BONUS.findall(subject):
        a, b = _num(a), _num(b)
        if a > 0 and b > 0:
            out.append(("bonus", b / (a + b)))
    m = _SPLIT.search(subject)
    if m:
        frm, to = _num(m.group(1)), _num(m.group(2))
        # A "split" that raises face value is a consolidation; the ratio still
        # holds, so no special case is needed -- only a zero would break it.
        if frm > 0 and to > 0 and frm != to:
            out.append(("split", to / frm))
    for d in _DIV.findall(subject):
        v = _num(d)
        if v > 0:
            out.append(("dividend", v))
    if _RIGHTS.search(subject) and not out:
        out.append(("rights", np.nan))
    return out


def parse(actions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sym, ex, subj in zip(actions["symbol"], actions["ex_date"], actions["subject"]):
        for kind, val in parse_subject(subj):
            rows.append((sym, ex, kind, val, subj))
    out = pd.DataFrame(rows, columns=["symbol", "ex_date", "kind", "value", "subject"])
    # The same event is often filed twice (AGM row and dividend row).
    return out.drop_duplicates(["symbol", "ex_date", "kind", "value"])


# ------------------------------------------------------------------ verify
def verify(parsed: pd.DataFrame, close: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep only price ratios the observed ex-date move actually supports.

    The subject line is free text written by a filings clerk; the price jump is
    the market. Where they disagree the price wins, because a wrong ratio is
    worse than a missing one: it manufactures a permanent level break in the
    adjusted series and a fake +/-50% return.
    """
    px = parsed[parsed["kind"].isin(("bonus", "split"))
                & parsed["column"].notna()].copy()
    if px.empty:
        return px.assign(observed=np.nan, verified=False), {"tested": 0, "verified": 0}

    prev = close.ffill().shift(1)
    obs = (close / prev)

    def look(sym, ex):
        if sym not in obs.columns:
            return np.nan
        i = obs.index.searchsorted(ex)
        return obs[sym].iloc[i] if i < len(obs.index) else np.nan

    px["observed"] = [look(c, d) for c, d in zip(px["column"], px["ex_date"])]

    # Legs sharing an ex-date COMPOUND, and must be checked as one event. ONGC
    # went ex "Bonus 1:1 And Face Value Split From Rs.10/- To Rs.5/-" on
    # 2011-02-08: 0.5 x 0.5 = 0.25 against an observed 0.236. Tested leg by leg,
    # 0.5 fails against 0.236 twice and BOTH are dropped, leaving one of the
    # market's largest names with a raw -76% print in the panel. So the product
    # is what gets verified, and the legs stand or fall together.
    px = px.drop_duplicates(["column", "ex_date", "kind", "value"])
    combined = px.groupby(["column", "ex_date"])["value"].prod().rename("combined")
    px = px.merge(combined, on=["column", "ex_date"], how="left")
    rel = px["observed"] / px["combined"]
    px["verified"] = rel.between(1 - RATIO_TOL, 1 + RATIO_TOL)

    events = px.drop_duplicates(["column", "ex_date"])
    stats = {"tested": int(events["observed"].notna().sum()),
             "verified": int(events["verified"].sum()),
             "rejected": int((events["observed"].notna() & ~events["verified"]).sum()),
             "unobserved": int(events["observed"].isna().sum()),
             "multi_leg": int((events["combined"] != events["value"]).sum())}
    return px, stats


def unexplained_jumps(close: pd.DataFrame, verified: pd.DataFrame,
                      threshold: float = 0.40) -> pd.DataFrame:
    """Large one-day drops with no verified action behind them.

    These are the coverage holes: rights issues, demergers, schemes of
    arrangement, and any event the record missed. Reported so their number is a
    measured quantity in the data report rather than an unknown.
    """
    prev = close.ffill().shift(1)
    ratio = close / prev
    drop = (ratio < threshold) & ratio.notna()
    if not drop.to_numpy().any():
        return pd.DataFrame(columns=["date", "symbol", "ratio"])
    idx = np.argwhere(drop.to_numpy())
    hits = pd.DataFrame({
        "date": close.index[idx[:, 0]],
        "symbol": close.columns[idx[:, 1]],
        "ratio": ratio.to_numpy()[idx[:, 0], idx[:, 1]],
    })
    known = set(zip(verified.loc[verified["verified"], "column"],
                    verified.loc[verified["verified"], "ex_date"]))
    return hits[[(s, d) not in known for s, d in zip(hits["symbol"], hits["date"])]]


# ------------------------------------------------------------------ factors
def price_factors(verified: pd.DataFrame, dates: pd.DatetimeIndex,
                  columns) -> pd.DataFrame:
    """Cumulative factor putting historical prices in TODAY's share terms.

    factor(t) = product of the ratio of every verified action with ex_date > t,
    so adjusted(t) = raw(t) * factor(t). A 1:1 bonus gives every date before the
    ex-date a factor of 0.5, which is exactly what makes the ex-date return come
    out at the real -0.6% instead of a fabricated -50.3%.
    """
    f = pd.DataFrame(1.0, index=dates, columns=columns, dtype="float64")
    v = verified[verified["verified"] & verified["column"].notna()]
    for col, g in v.groupby("column"):
        arr = np.ones(len(dates))
        for ex, ratio in zip(g["ex_date"], g["value"]):
            arr[dates < ex] *= ratio
        f[col] = arr
    return f


def dividend_matrix(parsed: pd.DataFrame, close: pd.DataFrame,
                    factors: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Per-share cash dividends on their ex-date, in ADJUSTED price units.

    The rupee amount is as-declared, so it pairs with the raw price and has to
    be scaled by the same factor before it can be added to an adjusted close.
    Anything above MAX_DIV_YIELD of the price is a parse error and is dropped.
    """
    d = parsed[(parsed["kind"] == "dividend") & parsed["column"].notna()]
    div = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    if d.empty:
        return div, {"applied": 0, "dropped": 0}
    g = (d[d["ex_date"].isin(close.index)]
         .groupby(["ex_date", "column"])["value"].sum().unstack())
    g = g.reindex(index=close.index, columns=close.columns).fillna(0.0)
    div = g * factors
    bad = div > (MAX_DIV_YIELD * close)
    return div.mask(bad, 0.0), {"applied": int((div > 0).sum().sum()),
                                "dropped": int(bad.sum().sum())}


# ------------------------------------------------------------------ build
def build(start_year: int = 2011, end_year: int = 2025,
          refresh: bool = False) -> pd.DataFrame:
    print(f"fetching NSE corporate actions {start_year}-{end_year}")
    raw = fetch_all(start_year, end_year, refresh)
    # The unparsed record is kept as well: it carries the filer's ISIN for every
    # name that ever filed, delisted ones included, which is the only source
    # that reaches them. continuity.py uses it to fill ISIN.
    raw.to_parquet(RAW / "nse_corpactions_raw.parquet", index=False)
    out = parse(raw)
    out.to_parquet(CA_OUT, index=False)
    n = out["kind"].value_counts()
    print(f"\n{len(raw):,} filings -> {len(out):,} parsed legs: "
          + ", ".join(f"{k} {v:,}" for k, v in n.items()))
    print(f"-> {CA_OUT}")
    return out


def load() -> pd.DataFrame:
    if not CA_OUT.exists():
        raise FileNotFoundError(
            f"{CA_OUT} missing -- run `python -m alphascout.data.corpactions`")
    return pd.read_parquet(CA_OUT)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2011)
    ap.add_argument("--end-year", type=int, default=2025)
    ap.add_argument("--refresh", action="store_true")
    build(**vars(ap.parse_args()))
