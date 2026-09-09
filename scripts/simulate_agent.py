import json
from alphascout.serving.mcp_server import (
    get_research_history,
    run_backtest,
    propose_next_experiment,
    robustness_report,
    stress_by_state
)

def run():
    print("=== Demo 1: Propose and Backtest ===")
    hyp_id = "rev_price_delta"
    print(f"Agent: I've been exploring short-horizon reversal ({hyp_id}) — what should I test next?")
    
    print("\nAgent: Let's run a few experiments to gather data.")
    for i in range(5):
        prop_res = propose_next_experiment(hyp_id, 10, 0.5)
        prop_dict = json.loads(prop_res)
        config = prop_dict["full_config"]
        bt_res = run_backtest(hyp_id, json.dumps(config))
    print(f"\nLast backtest result: {bt_res}")
    
    print("\n=== Demo 2: Robustness Check ===")
    print("Agent: Is this Sharpe 1.4 real, or did I tune my way into it?")
    
    print("\nTool call: robustness_report(hypothesis_id='rev_price_delta')")
    rob_res = robustness_report(hyp_id)
    print("Result:")
    print(rob_res)
    
    print("\nTool call: stress_by_state(hypothesis_id='rev_price_delta', config=...)")
    stress_res = stress_by_state(hyp_id, json.dumps(config))
    print("Result:")
    print(stress_res)

if __name__ == "__main__":
    run()
