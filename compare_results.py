"""
compare_results.py - collects the results of ALL datasets (pb, cd, all) and variants (plain, log) in one workbook:
    comparison/comparison_all.xlsx   (+ one csv per sheet in comparison/)
Sheets: headline | selected_models | all_models | chains_parameters | curves_fair | repeated_splits | step1 | shap_importance
(run_everything.py calls it at the end;  python compare_results.py  does it again at any time)
"""
import os, json, glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = ['pb', 'cd', 'all']
VARIANTS = ['plain', 'log']


def main():
    head, sel, allm, par, fair, rep, step1, shp = [], [], [], [], [], [], [], []
    for ds in DATASETS:
        base = os.path.join(HERE, ds)
        f1 = os.path.join(base, 'step1_model_comparison.csv')
        if os.path.exists(f1):
            d = pd.read_csv(f1).rename(columns={'Unnamed: 0': 'model'}); d.insert(0, 'dataset', ds); step1.append(d)
        for v in VARIANTS:
            d = os.path.join(base, f'run_{v}')
            if not os.path.exists(os.path.join(d, 'SCORES_final.json')):
                continue
            fin = json.load(open(os.path.join(d, 'SCORES_final.json')))
            S, best = fin['scores'], fin['best_per_stage']
            for st in 'TKba':
                for fam, r in S[st].items():
                    row = dict(dataset=ds, variant=v, stage=st, model=fam, selected=(best[st] == fam))
                    row.update({k: r[k] for k in ['r2_train', 'r2_test', 'r2_cv', 'gap_train_cv', 'r2_cv5_classic', 'r2_cv_log', 'r2_test_log',
                                                 'mae_test', 'mae_cv', 'n_clipped_train_test'] if k in r})
                    allm.append(row)
                    if best[st] == fam:
                        sel.append(row)
            p = pd.read_csv(os.path.join(d, 'Chains_parameters.csv')); p.insert(0, 'variant', v); p.insert(0, 'dataset', ds); par.append(p)
            h = dict(dataset=ds, variant=v, step1_model=fin.get('step1_model'),
                     **{f'model_{s}': best[s] for s in 'TKba'},
                     **{f'R2_test_{s}': S[s][best[s]]['r2_test'] for s in 'TKba'},
                     **{f'R2_cv_{s}': S[s][best[s]]['r2_cv'] for s in 'TKba'})
            fc = os.path.join(d, 'curve_metrics_summary.csv')
            if os.path.exists(fc):
                c = pd.read_csv(fc); c.insert(0, 'variant', v); c.insert(0, 'dataset', ds); fair.append(c)
                g = c[(c.chain == 'BEST') & (c.split == 'test') & (c.curves == 'all') & (c.metal == 'all')]
                if len(g):
                    g = g.iloc[0]
                    for k in ['n', 'median_R2_Gompertz', 'median_R2_DoseResponse', 'pct_R2>=0.8_Gompertz', 'pct_R2>=0.8_DoseResponse',
                              'median_MAE_C_Gompertz', 'median_MAE_C_DoseResponse']:
                        h[f'test_curves_{k}'] = g[k]
            fr = os.path.join(d, 'Repeated_splits_summary.csv')
            if os.path.exists(fr):
                r = pd.read_csv(fr); r.insert(0, 'variant', v); r.insert(0, 'dataset', ds); rep.append(r)
                m = r[(r.chain == 'BEST') & (r.statistic == 'median')]
                if len(m):
                    for k in ['R2_T', 'R2_K', 'R2_b', 'R2_a', 'median_curve_R2_Gompertz', 'median_curve_R2_DoseResponse']:
                        h[f'splits_median_{k}'] = float(m.iloc[0][k])
            head.append(h)
            for f in glob.glob(os.path.join(d, 'shap', '*_importance.csv')):
                x = pd.read_csv(f); x.insert(0, 'model', os.path.basename(f).replace('_importance.csv', '')); x.insert(0, 'variant', v); x.insert(0, 'dataset', ds); shp.append(x)
    sheets = [('headline', head), ('selected_models', sel), ('all_models', allm), ('chains_parameters', par), ('curves_fair', fair),
              ('repeated_splits', rep), ('step1', step1), ('shap_importance', shp)]
    out_dir = os.path.join(HERE, 'comparison'); os.makedirs(out_dir, exist_ok=True)
    with pd.ExcelWriter(os.path.join(out_dir, 'comparison_all.xlsx')) as xw:
        for name, v in sheets:
            if len(v) == 0:
                continue
            d = pd.DataFrame(v) if isinstance(v[0], dict) else pd.concat(v, ignore_index=True)
            d.round(3).to_excel(xw, sheet_name=name, index=False)
            d.round(3).to_csv(os.path.join(out_dir, f'{name}.csv'), index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 80)
    print(pd.DataFrame(head).round(2).T.to_string())
    print('saved:', os.path.join(out_dir, 'comparison_all.xlsx'))


if __name__ == '__main__':
    main()
