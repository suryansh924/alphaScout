"""Backfill the NSE bhavcopy archive into data/raw/nse_bhav/.

One request per trading day gets the whole market, so the full 2011-2025 window
is ~3,750 requests. NSE throttles, so this paces itself and is fully resumable:
each day is cached as a zip and non-trading days get a sentinel file, so a
re-run costs nothing for what is already on disk.
"""
from __future__ import annotations

import argparse

import pandas as pd
import requests
from tqdm import tqdm

from alphascout.config import RAW, market

CFG = market("nse")
WARMUP_START, END = CFG.warmup_start, CFG.end
from alphascout.data.nse import BHAV, fetch_day, parse_day

PANEL_LONG = RAW / "nse_candles.parquet"


def backfill(start: str, end: str, pace: float) -> dict[str, int]:
    days = pd.bdate_range(start, end)
    s = requests.Session()
    tally = {"ok": 0, "cached": 0, "holiday": 0, "fail": 0}
    fails: list[str] = []

    bar = tqdm(days, desc="bhavcopy", unit="day")
    for d in bar:
        r = fetch_day(d, s, pace=pace)
        tally[r] += 1
        if r == "fail":
            fails.append(f"{d:%Y-%m-%d}")
        bar.set_postfix(ok=tally["ok"], cached=tally["cached"],
                        hol=tally["holiday"], fail=tally["fail"])

    if fails:
        (BHAV / "_failed.txt").write_text("\n".join(fails))
        print(f"\n{len(fails)} days failed; listed in {BHAV/'_failed.txt'} -- re-run to retry")
    return tally


def consolidate(start: str, end: str) -> pd.DataFrame:
    """Parse every cached day into one long parquet."""
    days = pd.bdate_range(start, end)
    frames = [parse_day(d) for d in tqdm(days, desc="parsing", unit="day")]
    frames = [f for f in frames if not f.empty]
    if not frames:
        raise SystemExit("nothing cached -- run the backfill first")
    out = pd.concat(frames, ignore_index=True)
    out.to_parquet(PANEL_LONG, index=False)
    print(f"\n{len(out):,} rows, {out['symbol'].nunique():,} distinct symbols, "
          f"{out['date'].nunique():,} trading days -> {PANEL_LONG.name}")
    print(f"ISIN present on {out['isin'].notna().mean():.1%} of rows "
          "(old-format files carry none; backfilled from the symbol master)")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=WARMUP_START)
    ap.add_argument("--end", default=END)
    ap.add_argument("--pace", type=float, default=2.5, help="seconds between requests")
    ap.add_argument("--consolidate-only", action="store_true")
    a = ap.parse_args()

    if not a.consolidate_only:
        t = backfill(a.start, a.end, a.pace)
        print(f"\ndownloaded {t['ok']}, already cached {t['cached']}, "
              f"non-trading {t['holiday']}, failed {t['fail']}")
    consolidate(a.start, a.end)


if __name__ == "__main__":
    main()
