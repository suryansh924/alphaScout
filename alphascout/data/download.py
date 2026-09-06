"""Pull raw data from the vault into data/raw/.

Two artefacts:
  candles.parquet   long format (ts, symbol, open, high, low, close, volume)
  <ref>.parquet     one file per reference dataset

Resumable: candles are checkpointed per batch, so an interrupted run picks up
where it stopped instead of re-spending the monthly byte allowance.
"""
from __future__ import annotations

import argparse

import pandas as pd
from tqdm import tqdm

from alphascout.config import RAW, market

CFG = market("us")
WARMUP_START, END = CFG.warmup_start, CFG.end
from alphascout.data.lse import LSE

CANDLES = RAW / "candles.parquet"
CHECKPOINT_EVERY = 100

# Reference tables we need. All are pulled as whole-table exports rather than
# paged queries: filings and dividends cluster heavily on single dates (filing
# deadlines, ex-div dates), and a date with more than one page of rows stalls
# cursor-based paging. Paging returned 29k of financial_reports' 206k rows.
REFS = ["stock_splits", "dividends", "financial_reports",
        "company_profiles", "stock_fundamentals"]


def select_symbols(client: LSE, max_first_tick: str = "2025-01-01") -> list[str]:
    """Symbols with enough history to matter inside our window.

    Drops the ~1,300 names whose first_tick is 2026: those are recent catalog
    additions with no usable history, not IPOs.
    """
    cat = client.catalog("stocks")
    cat = cat[cat["first_tick"].notna()]
    keep = cat[cat["first_tick"] < max_first_tick]
    return sorted(keep["symbol"].astype(str).tolist())


def download_candles(client: LSE, symbols: list[str], resume: bool = True) -> pd.DataFrame:
    done: set[str] = set()
    frames: list[pd.DataFrame] = []
    if resume and CANDLES.exists():
        prev = pd.read_parquet(CANDLES)
        frames.append(prev)
        done = set(prev["symbol"].unique())
        print(f"resuming: {len(done)} symbols already on disk")

    todo = [s for s in symbols if s not in done]
    batch: list[pd.DataFrame] = []
    empty = 0

    for i, sym in enumerate(tqdm(todo, desc="candles", unit="sym"), 1):
        try:
            df = client.candles(sym, "1d", start=WARMUP_START, end=END)
        except Exception as e:                                  # noqa: BLE001
            tqdm.write(f"  {sym}: {type(e).__name__} {e}")
            continue
        if df.empty:
            empty += 1
            continue
        batch.append(df)
        if i % CHECKPOINT_EVERY == 0 or i == len(todo):
            frames.extend(batch)
            pd.concat(frames, ignore_index=True).to_parquet(CANDLES, index=False)
            batch = []

    if batch:
        frames.extend(batch)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.to_parquet(CANDLES, index=False)
    print(f"candles: {len(out):,} rows, {out['symbol'].nunique()} symbols "
          f"({empty} returned nothing)")
    return out


def download_refs(client: LSE) -> None:
    expected = {r["dataset"]: r.get("rows") for r in client._get("reference")}
    for name in REFS:
        path = RAW / f"{name}.parquet"
        if path.exists():
            print(f"{name}: already on disk, skipping")
            continue
        print(f"{name}: exporting...")
        df = client.export(name)
        if df.empty:
            print(f"  {name}: EMPTY")
            continue
        df.to_parquet(path, index=False)
        want = expected.get(name)
        flag = "" if want in (None, 0) or len(df) >= 0.99 * want else \
               f"  <-- SHORT, expected ~{want:,}"
        print(f"  {name}: {len(df):,} rows -> {path.name}{flag}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only N symbols (smoke test)")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--refs-only", action="store_true")
    a = ap.parse_args()

    client = LSE()
    print("usage before:", client.usage())
    download_refs(client)
    if not a.refs_only:
        syms = select_symbols(client)
        print(f"{len(syms)} symbols selected")
        if a.limit:
            syms = syms[: a.limit]
        download_candles(client, syms, resume=not a.no_resume)
    print("usage after:", client.usage())


if __name__ == "__main__":
    main()
