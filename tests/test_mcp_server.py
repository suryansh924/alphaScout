import json

import pytest

pytest.importorskip("mcp")

from alphascout import config
from alphascout.serving import mcp_server

pytestmark = pytest.mark.skipif(not (config.BENCH / "bench_v2.parquet").exists(),
                                reason="bench not built")


@pytest.fixture(autouse=True)
def history(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_server, "AGENT_HISTORY_FILE", str(tmp_path / "history.json"))


def run(cfg):
    return json.loads(mcp_server.run_backtest("rev_price_delta", json.dumps(cfg)))


def test_exact_config_is_returned():
    full = {"params": {"w": 5}, "decay": 4, "truncate": 0.005, "neutralization": "none",
            "universe": "top500"}
    df = mcp_server._get_bench()
    row = mcp_server._find_config(df[df["hypothesis_id"] == "rev_price_delta"], full)
    assert len(row) == 1
    assert run(full)["config_hash"] == row.iloc[0]["config_hash"]


@pytest.mark.parametrize("cfg", [
    {"params": {"w": 7}, "decay": 4, "truncate": 0.005, "universe": "top500"},  # not in grid
    {"params": {"w": 5}},                                                       # ambiguous
    {},
])
def test_never_substitutes_a_different_config(cfg):
    assert "error" in run(cfg)
