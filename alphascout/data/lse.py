"""Thin client for the London Strategic Edge vault API.

Only the surface Phase 0 needs: catalog, daily candles, and whole-table reference
datasets. Two things this wraps that matter:

  * Cloudflare fronts the API and rejects the default Python user agent with a
    403, which reads exactly like an auth failure. We always send a browser UA.
  * The query endpoints cap at 5,000 rows per page. Daily bars over our window
    are ~3,800 rows so they fit in one page, but `candles` paginates anyway so a
    longer window or a finer timeframe does not silently truncate.
"""
from __future__ import annotations

import time
from typing import Any

import pandas as pd
import requests

from alphascout.config import API_BASE, api_key

PAGE_ROWS = 5000
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AlphaScout/0.1"


class LSEError(RuntimeError):
    pass


class LSE:
    def __init__(self, key: str | None = None, calls_per_minute: int = 180):
        self.key = key or api_key()
        self._min_interval = 60.0 / calls_per_minute
        self._last_call = 0.0
        self.s = requests.Session()
        self.s.headers.update({"x-api-key": self.key, "User-Agent": UA,
                               "Accept": "application/json"})

    # ------------------------------------------------------------ transport
    def _get(self, path: str, **params: Any) -> Any:
        wait = self._min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        for attempt in range(5):
            r = self.s.get(f"{API_BASE}/{path}", params=params or None, timeout=120)
            self._last_call = time.monotonic()
            if r.status_code == 429:                      # rate limit / allowance
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 404:                      # symbol with no data
                return []
            if r.status_code >= 400:
                raise LSEError(f"HTTP {r.status_code} on /{path}: {r.text[:300]}")
            return r.json()
        raise LSEError(f"rate limited five times on /{path}")

    # ------------------------------------------------------------ discovery
    def usage(self) -> dict:
        return self._get("usage")

    def catalog(self, dataset: str | None = None) -> pd.DataFrame:
        rows = self._get("catalog")
        df = pd.DataFrame(rows)
        if dataset:
            df = df[df["dataset"] == dataset].reset_index(drop=True)
        return df

    # ------------------------------------------------------------ candles
    def candles(self, symbol: str, timeframe: str = "1d",
                start: str | None = None, end: str | None = None) -> pd.DataFrame:
        """OHLCV for one symbol. Paginates on the bar-open timestamp."""
        out: list[dict] = []
        cursor = start
        while True:
            page = self._get("candles", symbol=symbol, timeframe=timeframe,
                             start=cursor, end=end, order="asc", limit=PAGE_ROWS)
            if not page:
                break
            out.extend(page)
            if len(page) < PAGE_ROWS:
                break
            # Resume strictly after the last bar we got, or we loop forever.
            last = pd.Timestamp(page[-1]["ts"])
            nxt = (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            if nxt == cursor:
                break
            cursor = nxt
        if not out:
            return pd.DataFrame(columns=["ts", "symbol", "open", "high", "low",
                                         "close", "volume"])
        df = pd.DataFrame(out)
        df["ts"] = pd.to_datetime(df["ts"])
        return df.drop_duplicates(subset="ts").sort_values("ts").reset_index(drop=True)

    # ------------------------------------------------------------ reference
    def ref(self, dataset: str, **filters: Any) -> pd.DataFrame:
        """One reference dataset. Pages by offsetting the dataset's date column."""
        rows = self._get(f"ref/{dataset}", limit=PAGE_ROWS, **filters)
        return pd.DataFrame(rows)

    def ref_paged(self, dataset: str, date_col: str, start: str | None = None,
                  end: str | None = None, **filters: Any) -> pd.DataFrame:
        """Whole reference table, walked forward on its date column."""
        out: list[pd.DataFrame] = []
        cursor = start
        seen_last = None
        while True:
            page = self._get(f"ref/{dataset}", start=cursor, end=end, order="asc",
                             limit=PAGE_ROWS, **filters)
            if not page:
                break
            df = pd.DataFrame(page)
            out.append(df)
            if len(page) < PAGE_ROWS:
                break
            last = str(df[date_col].max())[:10]
            if last == seen_last:      # a single date exceeds one page; stop cleanly
                break
            seen_last, cursor = last, last
        if not out:
            return pd.DataFrame()
        df = pd.concat(out, ignore_index=True)
        # financial_reports carries a dict-valued `data` column, which is
        # unhashable, so dedupe on the row id when there is one.
        if "id" in df.columns:
            return df.drop_duplicates(subset="id").reset_index(drop=True)
        return df.drop_duplicates().reset_index(drop=True)

    # ------------------------------------------------------------ exports
    def export(self, dataset: str, timeout: int = 600, **spec: Any) -> pd.DataFrame:
        """Whole-table export via the job endpoint.

        Needed for reference tables with no date column (company_profiles,
        stock_fundamentals): they exceed the 5,000-row query page and have
        nothing to paginate on, so a plain /ref call silently truncates.
        """
        import io

        r = self.s.post(f"{API_BASE}/export",
                        json={"dataset": dataset, "format": "parquet", **spec},
                        timeout=120)
        if r.status_code >= 400:
            raise LSEError(f"export submit HTTP {r.status_code}: {r.text[:300]}")
        job = r.json()["job_id"]

        deadline = time.time() + timeout
        while time.time() < deadline:
            st = self._get(f"export/{job}")
            status = st.get("status")
            if status == "ready":
                dl = self.s.get(f"{API_BASE}/export/{job}/download", timeout=600)
                dl.raise_for_status()
                return pd.read_parquet(io.BytesIO(dl.content))
            if status in ("failed", "expired"):
                raise LSEError(f"export {dataset} {status}: {st}")
            time.sleep(3)
        raise LSEError(f"export {dataset} timed out after {timeout}s")
