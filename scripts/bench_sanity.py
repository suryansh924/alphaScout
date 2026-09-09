import pandas as pd
import numpy as np

def run_sanity_audit():
    df = pd.read_parquet('data/bench/bench.parquet')
    
    print("=" * 80)
    print("BENCHMARK SANITY AUDIT")
    print("=" * 80)
    print(f"Total configurations: {len(df)}")
    print(f"Number of hypotheses: {df['hypothesis_id'].nunique()}")
    print(f"Number of families: {df['family'].nunique()}")
    print("-" * 80)
    
    print("GLOBAL DISTRIBUTIONS (2012-2022)")
    metrics = ['sharpe_full', 'ic_mean', 'turnover', 'max_dd']
    quantiles = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]
    
    dist_df = df[metrics].quantile(quantiles).T
    dist_df.columns = ['min', 'p25', 'median', 'p75', 'p90', 'p95', 'max']
    print(dist_df.round(4).to_string())
    print("-" * 80)
    
    print("FAMILY-LEVEL PERFORMANCE")
    fam_grouped = df.groupby('family')['sharpe_full'].agg(
        n_configs='count',
        median='median',
        p90=lambda x: x.quantile(0.9),
        max='max'
    ).round(2)
    print(fam_grouped.sort_values('max', ascending=False).to_string())
    print("-" * 80)
    
    print("HYPOTHESIS-LEVEL PERFORMANCE (Top 10 by Max Sharpe)")
    hyp_grouped = df.groupby(['family', 'hypothesis_id']).agg(
        n_configs=('config_hash', 'count'),
        median_sharpe=('sharpe_full', 'median'),
        p90_sharpe=('sharpe_full', lambda x: x.quantile(0.9)),
        max_sharpe=('sharpe_full', 'max'),
        max_ic=('ic_mean', 'max'),
        median_turnover=('turnover', 'median')
    ).round(3).reset_index()
    
    top_hyps = hyp_grouped.sort_values('max_sharpe', ascending=False).head(10)
    print(top_hyps.to_string(index=False))
    
    print("-" * 80)
    print("Checking for 'Trap' Surfaces (Neighbor Stability on Best Configs)...")
    # Let's find the best config for a couple of top hypotheses and check its neighbors
    top_2 = df.sort_values('sharpe_full', ascending=False).drop_duplicates('hypothesis_id').head(2)
    for _, row in top_2.iterrows():
        hyp = row['hypothesis_id']
        best_sharpe = row['sharpe_full']
        print(f"\nHypothesis: {hyp} | Best Sharpe: {best_sharpe:.2f}")
        # Find neighbors: same hypothesis, differing by exactly one parameter/config axis (approximate by looking at median of the hypothesis)
        hyp_data = df[df['hypothesis_id'] == hyp]
        median_hyp_sharpe = hyp_data['sharpe_full'].median()
        print(f"  -> Hypothesis Median Sharpe: {median_hyp_sharpe:.2f}")
        print(f"  -> Spread (Max - Median): {best_sharpe - median_hyp_sharpe:.2f}")
        if (best_sharpe - median_hyp_sharpe) > 1.5:
            print("  -> Warning: Massive spike detected. This surface might be a trap.")
        else:
            print("  -> Looks like a relatively stable plateau or broad region.")

if __name__ == '__main__':
    run_sanity_audit()
