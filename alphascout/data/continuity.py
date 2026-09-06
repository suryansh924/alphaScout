"""Symbol continuity: which rows across 15 years are the SAME company.

The bhavcopy keys on ticker, and tickers move. MUNDRAPORT becomes ADANIPORTS in
2012; APPAPER -> IPAPPM -> ANDPAPER -> ANDHRAPAP between 2014 and 2020. A panel
keyed on the raw ticker reads every one of those as a delisting plus an IPO,
which corrupts delisting statistics, universe membership, and any return series
that spans the change. Until this is resolved the phrase "survivorship-free by
construction" is not earned, so it is resolved here, before the panel is built.

Two independent sources, and they check each other:

  symbolchange.csv   NSE's own rename master: (company, old, new, applicable_from).
                     1,058 rows back to 1999; 456 land inside 2011-2025 on tickers
                     the panel actually sees. It is INCOMPLETE -- it carries
                     WABCO-TVS -> WABCOINDIA in 2011 but not WABCOINDIA ->
                     ZFCVINDIA in 2022, and nothing for PHILIPCARB -> PCBL or
                     BURGERKING -> RBA. Maintenance appears to thin out after 2021.

  prev_close handoff On the first day a renamed ticker trades, NSE prints the OLD
                     ticker's last close as the new ticker's PrvsClsgPric, exact
                     to the paisa. BURGERKING closes 139.90 on 2022-02-16 and RBA
                     opens the next session with prev_close 139.90. That is an
                     exchange-generated link, it needs no ISIN, and it therefore
                     reaches the whole 2011-2025 window including every delisted
                     era. Measured against the master: it independently recovers
                     395 of 456 known renames (87%), contradicts the master on
                     ZERO of them, and finds 16 the master never recorded.

The two are unioned. Each is weak alone -- the master has gaps, the handoff misses
renames where the old ticker's last close was not carried -- and together they
cross-validate, which is why `audit()` re-measures the agreement on every build
rather than trusting a number written here once.

Resolution is DATE-AWARE, which matters because a freed ticker gets reassigned.
For a row (ticker s, date t) we follow only renames whose applicable_from is
LATER than t. So rows before DTIL's 2010 rename follow it; rows after it belong
to whoever holds DTIL now and stay put. A date-blind union-find would weld those
two companies into one security.

The result is a `security_id` -- the terminal ticker of the rename chain -- that
is stable for the life of the company. ISIN is carried alongside as an attribute,
NOT as the key: 89 tickers carry more than one ISIN (face-value changes reissue
it), so ISIN is not stable either. Neither field alone is an identity; the chain
is.
"""
from __future__ import annotations

import io
from itertools import pairwise

import pandas as pd
import requests

from alphascout.config import RAW

CHANGES = RAW / "nse_symbolchange.csv"
MASTER = RAW / "nse_equity_master.csv"
MAP_OUT = RAW / "nse_security_map.parquet"

BASE = "https://nsearchives.nseindia.com/content/equities"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://www.nseindia.com/",
    "Accept": "*/*",
}


# ------------------------------------------------------------------ fetch
def _get(url: str, dest, timeout: int = 60) -> bytes:
    """Cached GET. These two files are small and change rarely."""
    if dest.exists():
        return dest.read_bytes()
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return r.content


def fetch_changes(refresh: bool = False) -> pd.DataFrame:
    """NSE's rename master as (old, new, from_date). The file carries no header."""
    if refresh and CHANGES.exists():
        CHANGES.unlink()
    raw = _get(f"{BASE}/symbolchange.csv", CHANGES)
    df = pd.read_csv(io.BytesIO(raw), header=None, encoding="latin-1",
                     names=["company", "old", "new", "from_date"])
    for c in ("company", "old", "new"):
        df[c] = df[c].astype(str).str.strip()
    df["from_date"] = pd.to_datetime(df["from_date"].astype(str).str.strip(),
                                     format="%d-%b-%Y", errors="coerce")
    df = df[df["from_date"].notna() & (df["old"] != df["new"])]
    # One (old, new) pair can be listed twice; keep the earliest effective date.
    return (df.sort_values("from_date")
              .drop_duplicates(["old", "new"], keep="first")
              .reset_index(drop=True))


def fetch_master(refresh: bool = False) -> pd.DataFrame:
    """EQUITY_L: currently listed names with ISIN and listing date.

    Only names still listed today appear here, so it can never be the identity
    source -- that is exactly the survivorship hole. It is used to attach ISIN
    and a listing date to survivors, and for nothing else.
    """
    if refresh and MASTER.exists():
        MASTER.unlink()
    df = pd.read_csv(io.BytesIO(_get(f"{BASE}/EQUITY_L.csv", MASTER)))
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"SYMBOL": "symbol", "NAME OF COMPANY": "company",
                            "ISIN NUMBER": "isin", "DATE OF LISTING": "listed_on",
                            "FACE VALUE": "face_value"})
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df["isin"] = df["isin"].astype(str).str.strip()
    df["listed_on"] = pd.to_datetime(df["listed_on"].astype(str).str.strip(),
                                     format="%d-%b-%Y", errors="coerce")
    return df[["symbol", "company", "isin", "listed_on", "face_value"]]


# ------------------------------------------------------------------ inference
# A handoff is only believed when the two prices match this closely. The exchange
# copies the field verbatim, so this is a float-equality tolerance and nothing
# more -- it is deliberately NOT a "prices are similar" test. Loosening it to a
# few percent drops precision off a cliff: adjacent listings coincide constantly,
# and a wrong link welds two unrelated companies into one column, which is a
# worse failure than the missing rename it was meant to fix.
HANDOFF_RTOL = 1e-6
HANDOFF_MAX_GAP = 3      # trading days between the old ticker's last bar and the new one's first


def infer_renames(candles: pd.DataFrame) -> pd.DataFrame:
    """Recover renames from the prev_close handoff. Returns (old, new, from_date).

    Requires, all three:
      * the new ticker's first bar falls within HANDOFF_MAX_GAP trading days of
        the old ticker's last bar,
      * the new ticker's first prev_close equals the old ticker's last close,
      * the pairing is one-to-one -- an old ticker matching two new ones, or two
        old ones matching the same new ticker, is ambiguous and is dropped rather
        than guessed.
    """
    c = candles.sort_values("date")
    last = c.drop_duplicates("symbol", keep="last").set_index("symbol")
    first = c.drop_duplicates("symbol", keep="first").set_index("symbol")
    dates = pd.DatetimeIndex(sorted(c["date"].unique()))
    pos = {d: i for i, d in enumerate(dates)}

    by_first: dict[int, list[str]] = {}
    for sym, row in first.iterrows():
        by_first.setdefault(pos[row["date"]], []).append(sym)

    rows = []
    for old, row in last.iterrows():
        close = row["close"]
        if not (pd.notna(close) and close > 0):
            continue
        i = pos[row["date"]]
        for gap in range(1, HANDOFF_MAX_GAP + 1):
            for new in by_first.get(i + gap, []):
                if new == old:
                    continue
                pc = first.at[new, "prev_close"]
                if pd.notna(pc) and abs(pc - close) <= HANDOFF_RTOL * max(close, 1.0):
                    rows.append((old, new, first.at[new, "date"]))

    e = pd.DataFrame(rows, columns=["old", "new", "from_date"])
    if e.empty:
        return e
    ambiguous = e.duplicated("old", keep=False) | e.duplicated("new", keep=False)
    return e[~ambiguous].reset_index(drop=True)


def merge_sources(master: pd.DataFrame, inferred: pd.DataFrame) -> pd.DataFrame:
    """Union the two rename sources, master first where both know an edge.

    The master's applicable_from is the official date; the inferred one is the
    first day the new ticker traded, which can differ by a session. Where both
    have the edge the master's date wins.
    """
    m = master[["old", "new", "from_date"]].assign(source="master")
    if inferred.empty:
        return m
    known = set(zip(m["old"], m["new"]))
    add = inferred[[(o, n) not in known
                    for o, n in zip(inferred["old"], inferred["new"])]]
    add = add.assign(source="handoff")
    return pd.concat([m, add], ignore_index=True).sort_values("from_date")


# ------------------------------------------------------------------ chains
def build_chains(changes: pd.DataFrame) -> dict[str, list[tuple[pd.Timestamp, str]]]:
    """old ticker -> [(effective_date, new ticker), ...] sorted by date."""
    chains: dict[str, list[tuple[pd.Timestamp, str]]] = {}
    for old, new, d in zip(changes["old"], changes["new"], changes["from_date"]):
        chains.setdefault(old, []).append((d, new))
    for v in chains.values():
        v.sort()
    return chains


def resolve(symbol: str, on: pd.Timestamp,
            chains: dict[str, list[tuple[pd.Timestamp, str]]],
            max_hops: int = 12) -> str:
    """Terminal ticker for `symbol` as it existed on `on`.

    Follows only renames effective strictly after `on`, so a ticker that was
    freed and reassigned resolves to the company that held it at that date, not
    to the one that took the name later.
    """
    cur, cursor = symbol, on
    for _ in range(max_hops):
        nxt = [(d, s) for d, s in chains.get(cur, []) if d > cursor]
        if not nxt:
            return cur
        cursor, cur = nxt[0]
    return cur          # cycle guard; a rename loop would be a source defect


def security_map(candles: pd.DataFrame, changes: pd.DataFrame | None = None,
                 master: pd.DataFrame | None = None) -> pd.DataFrame:
    """(symbol, valid_from, valid_to) -> security_id, one row per observed ticker era.

    Renames are rare, so we resolve per (symbol, rename-era) rather than per row:
    a ticker's history is cut at each of its own rename dates and each piece gets
    one lookup. That is ~3,600 lookups instead of 5.8 million.
    """
    changes = fetch_changes() if changes is None else changes
    master = fetch_master() if master is None else master
    chains = build_chains(changes)

    span = candles.groupby("symbol")["date"].agg(["min", "max"])
    rows = []
    for sym, (lo, hi) in zip(span.index, span.to_numpy()):
        lo, hi = pd.Timestamp(lo), pd.Timestamp(hi)
        # Cut points: this ticker's own rename dates that fall inside its history.
        cuts = [d for d, _ in chains.get(sym, []) if lo < d <= hi]
        bounds = [lo] + sorted(cuts) + [hi + pd.Timedelta(days=1)]
        for a, b in pairwise(bounds):
            rows.append((sym, a, b - pd.Timedelta(days=1),
                         resolve(sym, a, chains)))

    m = pd.DataFrame(rows, columns=["symbol", "valid_from", "valid_to", "security_id"])

    # ISIN as an attribute of the security, from three sources in order of
    # directness. The bhavcopy only carries ISIN from 2024-07, and EQUITY_L only
    # lists survivors, so on their own they leave every delisted name blank --
    # which is exactly the population this panel exists to keep. The corporate
    # actions record covers the whole window INCLUDING delisted names, so it is
    # what fills the hole.
    obs = candles[candles["isin"].notna()][["symbol", "date", "isin"]]
    if not obs.empty:
        obs = obs.sort_values("date").drop_duplicates("symbol", keep="last")
        m = m.merge(obs[["symbol", "isin"]], on="symbol", how="left")
    else:
        m["isin"] = pd.NA
    m = m.merge(master[["symbol", "isin", "company"]].rename(columns={"isin": "isin_master"}),
                left_on="security_id", right_on="symbol", how="left",
                suffixes=("", "_m")).drop(columns=["symbol_m"])
    m["isin"] = m["isin"].fillna(m["isin_master"])
    m["isin"] = m["isin"].fillna(m["symbol"].map(_isin_from_corpactions()))
    return m.drop(columns=["isin_master"])


def _isin_from_corpactions() -> dict[str, str]:
    """ticker -> ISIN, from the corporate actions record. Optional by design.

    Every filing carries the filer's ISIN, and companies keep filing right up to
    the point they leave the exchange, so this reaches names no survivor list
    can. If corpactions has not been built yet the map is simply empty and ISIN
    coverage is lower -- nothing downstream breaks.
    """
    src = RAW / "nse_corpactions.parquet"
    if not src.exists():
        return {}
    ca = pd.read_parquet(RAW / "nse_corpactions_raw.parquet") if (
        RAW / "nse_corpactions_raw.parquet").exists() else None
    if ca is None:
        return {}
    ca = ca[ca["isin"].astype(str).str.match(r"^IN[A-Z0-9]", na=False)]
    ca = ca.sort_values("ex_date").drop_duplicates("symbol", keep="last")
    return dict(zip(ca["symbol"].astype(str).str.strip(), ca["isin"].astype(str).str.strip()))


def apply_map(candles: pd.DataFrame, smap: pd.DataFrame) -> pd.DataFrame:
    """Attach security_id to every candle row via its (symbol, date) era."""
    out = candles.merge(smap[["symbol", "valid_from", "valid_to", "security_id"]],
                        on="symbol", how="left")
    era = (out["date"] >= out["valid_from"]) & (out["date"] <= out["valid_to"])
    out = out[era].drop(columns=["valid_from", "valid_to"])
    out["security_id"] = out["security_id"].fillna(out["symbol"])
    return out


# ------------------------------------------------------------------ audit
def audit(candles: pd.DataFrame, smap: pd.DataFrame, changes: pd.DataFrame,
          master: pd.DataFrame | None = None,
          inferred: pd.DataFrame | None = None) -> dict:
    """Re-measure, on every build, the two claims the panel rests on.

    1. ISIN never contradicts the rename graph. Only testable from 2024-07, when
       the bhavcopy starts carrying ISIN, so it covers a short window -- which is
       exactly why it is not the only check.
    2. The two rename sources agree. `handoff_contradicts_master` is the sharp
       one: the handoff rule and NSE's own master are independent, so a non-zero
       count means one of them is wrong and neither can be trusted until it is
       understood. Recall is informational; contradictions are not.
    """
    obs = candles[candles["isin"].notna()]
    first = (obs.groupby(["isin", "symbol"])["date"].min()
                .reset_index().sort_values(["isin", "date"]))
    known = set(zip(changes["old"], changes["new"]))
    missing = []
    for isin, g in first.groupby("isin"):
        s = g["symbol"].tolist()
        for a, b in pairwise(s):
            if (a, b) not in known:
                missing.append((isin, a, b))

    cross = {}
    if master is not None and inferred is not None and not inferred.empty:
        seen = set(candles["symbol"].unique())
        in_window = master[master["old"].isin(seen) & master["new"].isin(seen)]
        m_edges = dict(zip(in_window["old"], in_window["new"]))
        i_edges = dict(zip(inferred["old"], inferred["new"]))
        agree = sum(1 for o, n in i_edges.items() if m_edges.get(o) == n)
        contra = sum(1 for o, n in i_edges.items() if o in m_edges and m_edges[o] != n)
        cross = {"master_edges_in_window": len(m_edges),
                 "handoff_edges": len(i_edges),
                 "handoff_recovers_master": agree,
                 "handoff_contradicts_master": contra,
                 "handoff_only": len(i_edges) - agree - contra}

    merged = smap[smap["symbol"] != smap["security_id"]]
    return {**cross,
        "tickers_observed": int(candles["symbol"].nunique()),
        "securities": int(smap["security_id"].nunique()),
        "renamed_tickers": int(merged["symbol"].nunique()),
        "rename_edges_in_window": int((
            changes["from_date"].between(candles["date"].min(), candles["date"].max())
            & changes["old"].isin(candles["symbol"].unique())).sum()),
        "isin_links_missing_from_master": len(missing),
        "missing_examples": missing[:10],
        "isin_coverage": float(smap["isin"].notna().mean()),
    }


def build(refresh: bool = False) -> pd.DataFrame:
    candles = pd.read_parquet(RAW / "nse_candles.parquet",
                              columns=["symbol", "date", "close", "prev_close", "isin"])
    master_changes = fetch_changes(refresh)
    listed = fetch_master(refresh)
    inferred = infer_renames(candles)
    changes = merge_sources(master_changes, inferred)
    changes.to_parquet(RAW / "nse_renames.parquet", index=False)

    smap = security_map(candles, changes, listed)
    smap.to_parquet(MAP_OUT, index=False)

    a = audit(candles, smap, changes, master_changes, inferred)
    print(f"{a['tickers_observed']:,} tickers collapse to {a['securities']:,} securities "
          f"({a['renamed_tickers']:,} tickers renamed)")
    print(f"rename graph: {len(changes):,} edges = "
          f"{a['master_edges_in_window']:,} from NSE's master "
          f"+ {a['handoff_only']:,} the master never recorded")
    print(f"cross-check: the prev_close handoff independently recovers "
          f"{a['handoff_recovers_master']:,}/{a['master_edges_in_window']:,} "
          f"({a['handoff_recovers_master'] / max(a['master_edges_in_window'], 1):.0%}) "
          f"of the master's edges and CONTRADICTS it on "
          f"{a['handoff_contradicts_master']}")
    if a["handoff_contradicts_master"]:
        print("  WARNING: the two sources disagree. Neither is trustworthy until "
              "the disagreement is understood -- do not build the panel on this.")
    print(f"ISIN attached to {a['isin_coverage']:.1%} of ticker-eras")
    if a["isin_links_missing_from_master"]:
        print(f"note: {a['isin_links_missing_from_master']} ISIN-implied renames are "
              f"absent from symbolchange.csv: {a['missing_examples'][:3]}")
    print(f"-> {MAP_OUT}")
    return smap


def load() -> pd.DataFrame:
    if not MAP_OUT.exists():
        raise FileNotFoundError(
            f"{MAP_OUT} missing -- run `python -m alphascout.data.continuity`")
    return pd.read_parquet(MAP_OUT)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download NSE masters")
    build(**vars(ap.parse_args()))
