"""Decide whether the LSE databank can back AlphaScout's Phase 0 panel.

Answers the three questions that determine viability:
  1. Does the catalog contain DELISTED names?  (survivorship — the dealbreaker)
  2. Do financial_reports carry an ANNOUNCEMENT date or only a fiscal date?
  3. Is market_cap / shares outstanding available anywhere?

Usage:  LSE_KEY=lse_live_... python scripts/verify_lse.py
"""
import json
import os
import sys
import urllib.parse
import urllib.request

BASE = "https://api.londonstrategicedge.com/vault"
KEY = os.environ.get("LSE_KEY")
if not KEY:
    sys.exit("set LSE_KEY=lse_live_... first")


def get(path, **params):
    url = f"{BASE}/{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={
        "x-api-key": KEY,
        # Cloudflare fronts this API and 403s the default Python-urllib UA.
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)",
        "Accept": "application/json",
    })
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:300]
        raise SystemExit(f"HTTP {e.code} on /{path}: {body}")


print("=== usage / limits ===")
print(json.dumps(get("usage"), indent=2))

# ---------------------------------------------------------------- Q1
print("\n=== Q1. SURVIVORSHIP: are delisted names in the catalog? ===")
cat = [r for r in get("catalog") if r.get("dataset") == "stocks"]
print(f"stock symbols in catalog: {len(cat)}")

# A live name's last_tick is within days of today. A delisted one is stale.
stale = [r for r in cat if (r.get("last_tick") or "9999") < "2026-06-01"]
print(f"symbols with last_tick before 2026-06-01: {len(stale)}  "
      f"({100*len(stale)/max(len(cat),1):.1f}%)")
for r in sorted(stale, key=lambda r: r.get("last_tick") or "")[:15]:
    print(f"   {r['symbol']:<8} first={r.get('first_tick','')[:10]} "
          f"last={r.get('last_tick','')[:10]}")
print("VERDICT: >5% stale => delisted names present, survivorship is survivable.")
print("         ~0% stale => CURRENT LISTINGS ONLY, same bias as Stooq.")

# How many have history reaching back before 2012 (needed for fold 1 + warmup)?
deep = [r for r in cat if (r.get("first_tick") or "9999") < "2011-01-01"]
print(f"\nsymbols with history before 2011-01-01: {len(deep)}  "
      f"<- your usable cross-section at the start of fold 1")

# ---------------------------------------------------------------- Q2
print("\n=== Q2. LOOKAHEAD: what date does financial_reports carry? ===")
fr = get("ref/financial_reports", symbol="AAPL", report_type="income",
         period="FY", limit=5)
if fr:
    print("columns:", sorted(fr[0].keys()))
    for row in fr[:3]:
        print("  ", {k: v for k, v in row.items()
                     if "date" in k.lower() or "period" in k.lower()
                     or "fisc" in k.lower() or "fil" in k.lower()})
    print("VERDICT: a filing/accepted/published date => align to it directly.")
    print("         only a fiscal period-end date => YOU must add the 45-day lag.")
else:
    print("no rows returned for AAPL")

# ---------------------------------------------------------------- Q3
print("\n=== Q3. market_cap / shares outstanding available? ===")
for ds in ("stock_fundamentals", "company_profiles"):
    try:
        rows = get(f"ref/{ds}", symbol="AAPL", limit=2)
        cols = sorted(rows[0].keys()) if rows else []
        print(f"\n{ds}: {len(cols)} columns")
        print("  ", cols)
        hits = [c for c in cols if any(t in c.lower() for t in
                ("share", "cap", "sector", "industry", "float"))]
        print("   RELEVANT:", hits or "none")
    except Exception as e:
        print(f"\n{ds}: ERROR {e}")

# ---------------------------------------------------------------- sanity
print("\n=== sanity: one daily pull fits in a single page? ===")
c = get("candles", symbol="AAPL", timeframe="1d",
        start="2011-01-01", end="2025-12-31", limit=5000)
print(f"AAPL daily rows 2011-2025: {len(c)}  (page cap 5000)")
print("first:", c[0] if c else None)
print("last :", c[-1] if c else None)
if len(c) >= 5000:
    print("WARNING: hit the page cap, you must paginate by start date.")
