"""
observed_points_metrics.py - accuracy of the predicted curves against the RAW experimental points (not against the fitted curve).
No model is re-run: it reads Chains_predictions.csv (predicted parameters of every chain) and the raw curves of the data xlsx.

    python observed_points_metrics.py <folder> [<another folder> ...]      e.g.  python observed_points_metrics.py pb cd all
    (the variants run_plain and run_log inside every folder are processed)
Written in every run_<variant>/ :
    observed_points_per_curve.csv   one row per curve and chain: R2, MAE, RMSE of C/C0 at the measured times
    observed_points_summary.csv     medians / shares per chain, split (train/test), curve type (complete/incomplete) and metal,
                                    plus pooled MAE and RMSE over all measured points
Notes
  * the measured points of an incomplete curve end before C/C0 = 0.9; the part after that is never measured, so the comparison
    covers exactly the part of the curve that was observed (for complete curves: the whole curve).
  * 'Fit_R2' = R2 of the curve built from the TRUE (fitted) parameters against the raw points = how well the Gompertz / Dose-Response
    equation itself describes the experiment.  It is the upper limit for the predicted curve.
  * the raw curves start at (0, 0) as in Step 1.
"""
import os, sys, glob
import numpy as np
import pandas as pd
import warnings
from sklearn.metrics import r2_score
warnings.filterwarnings('ignore')
np.seterr(all='ignore')

DROP = {'cd': [37], 'pb': [], 'all': [37]}

def _extra_drop(folder):
    """samples that a Step-1 variant removed from the analysis (written by Step 1 to extra_drop.json; none in the main run)"""
    import json
    p = os.path.join(folder, 'extra_drop.json')
    return list(json.load(open(p))) if os.path.exists(p) else []



def G(t, K, T): return np.exp(-np.exp((T - t) / K))
def D(t, a, b): return 1 - 1 / (1 + (t / b) ** a)


def raw_curves(folder):
    f = sorted(glob.glob(os.path.join(folder, 'semifinal*_filled.xlsx')))[0]
    metal = os.path.basename(f).replace('semifinal', '').split('_')[0]
    s1 = pd.read_excel(f, sheet_name='Sheet1'); s1.insert(0, 'no', range(1, len(s1) + 1))
    s2 = pd.read_excel(f, sheet_name='Sheet2', header=None)
    curves = {}
    for i in range(s2.shape[1] // 2):
        d = s2.iloc[:, [2 * i, 2 * i + 1]].dropna().astype(float).values
        if d[0, 0] > 0: d = np.vstack([[0, 0], d])
        curves[i + 1] = d
    s1 = s1[~s1.no.isin(DROP.get(metal, []) + _extra_drop(folder))].sort_values('no', ignore_index=True)   # row order of Chains_predictions.csv
    if 'metal_type' in s1.columns:
        s1['metal'] = s1.metal_type.map(lambda v: 'Cd' if abs(v - 1.69) < 1e-6 else 'Pb')
    else:
        s1['metal'] = {'pb': 'Pb', 'cd': 'Cd'}.get(metal, metal)
    return s1[['no', 'metal']], curves


def scores(y, yp):
    return (r2_score(y, yp) if len(y) > 2 and np.ptp(y) > 0 else np.nan, float(np.abs(y - yp).mean()), float(np.sqrt(np.mean((y - yp) ** 2))))


def process(folder, variant):
    run = os.path.join(folder, f'run_{variant}')
    fp = os.path.join(run, 'Chains_predictions.csv')
    if not os.path.exists(fp): return
    P = pd.read_csv(fp)
    S, curves = raw_curves(folder)
    chains = sorted({c.split('_', 1)[1] for c in P.columns if c.startswith('T_')})
    rows, pooled = [], {}
    for _, r in P.iterrows():
        i = int(r['row']); no = int(S.loc[i, 'no']); d = curves[no]; t, y = d[:, 0], d[:, 1]
        fit = {'Gompertz': scores(y, G(t, r['K'], r['T'])), 'DoseResponse': scores(y, D(t, r['a'], r['b']))}
        for ch in chains:
            Kp, Tp, ap, bp = max(r[f'K_{ch}'], 1e-6), r[f'T_{ch}'], max(r[f'a_{ch}'], 1e-6), max(r[f'b_{ch}'], 1e-6)
            for model, yp in (('Gompertz', G(t, Kp, Tp)), ('DoseResponse', D(t, ap, bp))):
                R2, MAE, RMSE = scores(y, yp)
                rows.append(dict(row=i, no=no, split=r['split'], metal=S.loc[i, 'metal'], complete=bool(y[-1] >= 0.9), n_points=len(y),
                                 chain=ch, model=model, R2=R2, MAE=MAE, RMSE=RMSE, Fit_R2=fit[model][0]))
    df = pd.DataFrame(rows)
    med_fit = df[(df.chain == 'BEST')].groupby('model').Fit_R2.median()
    if med_fit.min() < 0.5:     # a wrong row alignment or wrong data file would show up here
        raise SystemExit(f'{run}: median R2 of the TRUE-parameter curves against the raw points is only {med_fit.round(2).to_dict()} -> row alignment wrong?')
    df.round(5).to_csv(os.path.join(run, 'observed_points_per_curve.csv'), index=False)
    out = []
    df['type'] = np.where(df.complete, 'complete', 'incomplete')
    groups = [('all', df)]
    for key in ('type', 'metal'):
        for v, g in df.groupby(key): groups.append((v, g))
    for ch in chains:
        for sp in ('train', 'test'):
            for label, g in groups:
                for model in ('Gompertz', 'DoseResponse'):
                    h = g[(g.chain == ch) & (g.split == sp) & (g.model == model)]
                    if not len(h): continue
                    # pooled MAE / RMSE over all measured points of these curves
                    npnt = h.n_points.values
                    out.append(dict(chain=ch, split=sp, group=label, model=model, curves=len(h),
                                    median_R2=h.R2.median(), pct_R2_ge_0_8=100 * (h.R2 >= 0.8).mean(),
                                    median_MAE_C=h.MAE.median(), median_RMSE_C=h.RMSE.median(),
                                    pooled_MAE_C=float(np.average(h.MAE, weights=npnt)),
                                    pooled_RMSE_C=float(np.sqrt(np.average(h.RMSE ** 2, weights=npnt))),
                                    median_Fit_R2=h.Fit_R2.median()))
    pd.DataFrame(out).round(4).to_csv(os.path.join(run, 'observed_points_summary.csv'), index=False)
    s = pd.DataFrame(out)
    s = s[(s.chain == 'BEST') & (s.group == 'all')][['split', 'model', 'curves', 'median_R2', 'median_MAE_C', 'median_Fit_R2']]
    print(f'[{os.path.basename(folder)}/run_{variant}] BEST chain, all curves'); print(s.round(3).to_string(index=False))


if __name__ == '__main__':
    here = os.getcwd()
    for folder in (sys.argv[1:] or ['pb', 'cd', 'all']):
        for v in ('plain', 'log'):
            process(os.path.abspath(folder), v)
