"""Write docs/dashboard.html: a self-contained page over data/control/results/.

    python scripts/build_dashboard.py
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "control" / "results"
OUT = ROOT / "docs" / "dashboard.html"
TEMPLATE = Path(__file__).with_name("dashboard_template.html")


def records(name: str) -> list[dict]:
    return json.loads(pd.read_csv(RESULTS / name).to_json(orient="records"))


def main() -> None:
    curves = pd.concat([
        pd.read_csv(RESULTS / f"{m}_curves.csv").assign(market=m, world="current")
        for m in ["us", "nse"]
    ])
    extra = pd.read_csv(RESULTS / "phase2_us_curves.csv").query(
        "world == 'current' and strategy in ['TPE', 'NEI-BO']").assign(market="us")
    curves = pd.concat([curves, extra]).query(
        "uplift > 0 and strategy in ['GP-BO', 'Random', 'TPE', 'NEI-BO']")
    data = {
        "curves": json.loads(curves[["market", "uplift", "strategy", "step", "found"]]
                             .round(4).to_json(orient="records")),
        "means": records("phase2_us_summary.csv"),
        "tests": records("phase2_us_comparisons.csv"),
        "first": [{**r, "market": m} for m in ["us", "nse"]
                  for r in records(f"{m}_summary.csv") if r["budget"] == 50 and r["uplift"] > 0],
        "firstTests": [{**r, "market": m} for m in ["us", "nse"]
                       for r in records(f"{m}_comparisons.csv") if r["primary"]],
        "power": records("power.csv"),
    }
    html = TEMPLATE.read_text().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    OUT.write_text(html)
    print(f"{OUT} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
