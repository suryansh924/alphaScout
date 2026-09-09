import pandas as pd
import numpy as np
import json

def run_deep_audit():
    df = pd.read_parquet('data/bench/bench.parquet')
    df = pd.read_parquet('data/bench/bench_v2.parquet')
    
    print("=" * 80)
    print("A. HYPOTHESIS SANITY")
    print("=" * 80)
    hyp_grouped = df.groupby(['family', 'hypothesis_id']).agg(
        n_configs=('config_hash', 'count'),
        median_sharpe=('sharpe_full', 'median'),
        p25_sharpe=('sharpe_full', lambda x: x.quantile(0.25)),
        p75_sharpe=('sharpe_full', lambda x: x.quantile(0.75)),
        max_sharpe=('sharpe_full', 'max'),
        median_ic=('ic_mean', 'median'),
        max_ic=('ic_mean', 'max'),
        median_turnover=('turnover', 'median')
    ).round(3).reset_index()
    
    print(hyp_grouped.sort_values('max_sharpe', ascending=False).head(15).to_string(index=False))
    
    print("\n" + "=" * 80)
    print("B. GLOBAL PARAMETER SENSITIVITY (Does changing grid params matter?)")
    print("=" * 80)
    for param in ['decay', 'truncation', 'neutralization', 'universe']:
        print(f"\n--- Sensitivity to {param} ---")
        param_agg = df.groupby(param)['sharpe_full'].agg(['count', 'mean', 'median', 'std']).round(3)
        print(param_agg.to_string())
        
    print("\n" + "=" * 80)
    print("C. TRUE NEIGHBOR STABILITY (Identifying Traps vs Plateaus)")
    print("=" * 80)
    
    stability_records = []
    
    for hyp in df['hypothesis_id'].unique():
        hyp_df = df[df['hypothesis_id'] == hyp]
        
        # Find best config
        best_idx = hyp_df['sharpe_full'].idxmax()
        best_row = hyp_df.loc[best_idx]
        best_sharpe = best_row['sharpe_full']
        
        try:
            best_params = json.loads(best_row['params'])
        except:
            best_params = {}
            
        best_decay = best_row['decay']
        best_trunc = best_row['truncation']
        best_neut = best_row['neutralization']
        best_univ = best_row['universe']
        
        # Find neighbors (distance == 1)
        neighbors = []
        for _, row in hyp_df.iterrows():
            if row['config_hash'] == best_row['config_hash']:
                continue
                
            try:
                row_params = json.loads(row['params'])
            except:
                row_params = {}
                
            dist = 0
            # Check grid params
            if row['decay'] != best_decay: dist += 1
            if row['truncation'] != best_trunc: dist += 1
            if row['neutralization'] != best_neut: dist += 1
            if row['universe'] != best_univ: dist += 1
            
            # Check hypothesis params
            all_keys = set(best_params.keys()).union(set(row_params.keys()))
            for k in all_keys:
                if best_params.get(k) != row_params.get(k):
                    dist += 1
                    
            if dist == 1:
                neighbors.append(row['sharpe_full'])
                
        if len(neighbors) > 0:
            mean_n = np.mean(neighbors)
            med_n = np.median(neighbors)
            worst_n = np.min(neighbors)
            std_n = np.std(neighbors)
            
            # Simple heuristic for spike vs plateau
            # If best - median neighbor > 1.0, it's a spike
            shape = "SPIKE (Trap)" if (best_sharpe - med_n) > 1.0 else "PLATEAU"
            if (best_sharpe - med_n) > 1.5: shape = "MASSIVE SPIKE"
            
            stability_records.append({
                'hypothesis': hyp,
                'n_neighbors': len(neighbors),
                'best_sharpe': best_sharpe,
                'med_neighbor': med_n,
                'mean_neighbor': mean_n,
                'worst_neighbor': worst_n,
                'neighbor_std': std_n,
                'shape': shape
            })
            
    stab_df = pd.DataFrame(stability_records).round(3)
    stab_df = stab_df.sort_values('best_sharpe', ascending=False)
    print(stab_df[['hypothesis', 'n_neighbors', 'best_sharpe', 'med_neighbor', 'worst_neighbor', 'neighbor_std', 'shape']].to_string(index=False))

if __name__ == '__main__':
    run_deep_audit()
