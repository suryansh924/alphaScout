import json
import time
from alphascout.serving.mcp_server import propose_next_experiment, run_backtest, robustness_report, stress_by_state

print("="*60)
print("ALPHA SCOUT - PHASE 8: TRUE AGENTIC WORKFLOW")
print("="*60)

hypothesis = "mom_price_delta_long"

print(f"\n[1] Agent proposes next experiment for '{hypothesis}'...")
t0 = time.time()
prop_str = propose_next_experiment(hypothesis, budget=10, lambda_robust=0.5)
prop = json.loads(prop_str)
print(f"Proposal generated in {time.time()-t0:.2f}s")
print(f"Rationale: {prop.get('rationale')}")

if "error" in prop:
    print("Error:", prop["error"])
    exit()

config = prop["full_config"]
print(f"Predicted Sharpe: {prop['predicted']['mu']:.3f} ± {prop['predicted']['sigma']:.3f}")

print("\n[2] Agent runs LIVE HISTORICAL BACKTEST (recompute mode)...")
t1 = time.time()
bt_str = run_backtest(hypothesis, json.dumps(config), mode="recompute")
bt = json.loads(bt_str)
print(f"Backtest completed in {time.time()-t1:.2f}s")

if "error" in bt:
    print("Error:", bt["error"])
    exit()

realized_sharpe = bt["sharpe"]
pred_err = realized_sharpe - prop['predicted']['mu']
print(f"Realized Sharpe:  {realized_sharpe:.3f} (CI: {bt['ci_95'][0]:.3f} - {bt['ci_95'][1]:.3f})")
print(f"Prediction Error: {pred_err:+.3f}")
print(f"Turnover:         {bt['turnover']:.3f}")
print(f"IC:               {bt['ic']:.3f}")
print(f"Drawdown:         {bt['drawdown']:.3f}")

print("\n[3] Agent evaluates robustness over its entire search history...")
t2 = time.time()
rob_str = robustness_report(hypothesis)
rob = json.loads(rob_str)
print(f"Robustness report generated in {time.time()-t2:.2f}s")

if "error" not in rob and rob.get("verdict") != "insufficient_evidence":
    print(f"Configs Tried:  {rob['n_configs_tried']}")
    print(f"Deflated SR:    {rob['dsr']:.3f}")
    print(f"Prob. Backtest Overfitting (PBO): {rob['pbo']:.3f}")
    print(f"Verdict:        {rob['verdict'].upper()}")
else:
    print(rob)

print("\n[4] Agent tests config under different market regimes (Stress Test)...")
t3 = time.time()
stress_str = stress_by_state(hypothesis, json.dumps(config))
stress = json.loads(stress_str)
print(f"Stress test completed in {time.time()-t3:.2f}s")

if "error" not in stress:
    print("Sharpe by Volatility Tercile:")
    for t in stress.get("by_vol_tercile", []):
        print(f"  {t['tercile'].ljust(5)}: {t['sharpe']:.3f} (N={t['n_days']})")
else:
    print(stress)

print("\nDONE.")
