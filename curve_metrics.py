"""
curve_metrics.py - FAIR curve accuracy for every chain, the same for lead, cadmium and all.  No model is re-run
(it only reads Chains_predictions.csv = true and predicted parameters of every chain).

    python curve_metrics.py <folder with the Step notebooks and the data xlsx> [<another folder> ...]
    (the variants run_plain and run_log inside every folder are processed)
Files written in every run_<variant>/ :
    curve_metrics_per_curve.csv   one row per curve and chain
    curve_metrics_summary.csv     medians / shares per chain, split (train/test), curve type (complete/incomplete) and metal
and one  curve_metrics_summary_all.xlsx  (next to this script) with everything together.

Why: the R2 of the old curve tables was computed on a different set of points for complete curves (101 points, uniform in C) and for
incomplete curves (35 points, 31 of them at C <= 0.3).  Here EVERY curve (and both models) is judged on the same kind of grid:
200 equally spaced times from 0 to the time at which the TRUE curve reaches C/C0 = 0.99.  Reported:
    R2 of the curve (+ share of curves in the 4 accuracy classes), MAE of C/C0,
    relative error of the breakthrough time (C/C0 = 0.05) and of the exhaustion time (C/C0 = 0.95).
"""
import os, sys, glob
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

CATS = [(-np.inf, 0.6, 'Low'), (0.6, 0.8, 'Medium'), (0.8, 0.9, 'High'), (0.9, np.inf, 'Very High')]
DROP = {'cd': [37], 'pb': [], 'all': [37]}

def _extra_drop(folder):
    """samples that a Step-1 variant removed from the analysis (written by Step 1 to extra_drop.json; none in the main run)"""
    import json
    p = os.path.join(folder, 'extra_drop.json')
    return list(json.load(open(p))) if os.path.exists(p) else []



def G(t, K, T): return np.exp(-np.exp((T - t) / K))
def D(t, a, b): return 1 - 1 / (1 + (t / b) ** a)
def tG(C, K, T): return T - K * np.log(-np.log(C))
def tD(C, a, b): return b * (C / (1 - C)) ** (1 / a)


def sample_table(folder):
    """completeness (last C >= 0.9), metal and T0 (time at C/C0 = 1/e of the raw curve) of every sample, in the row order of Chains_predictions.csv:
    Step 1 sorts the final dataframe by the experiment number 'no', so row i = the i-th remaining experiment in the order of 'no'."""
    f = sorted(glob.glob(os.path.join(folder, 'semifinal*_filled.xlsx')))[0]
    metal = os.path.basename(f).replace('semifinal', '').split('_')[0]
    s1 = pd.read_excel(f, sheet_name='Sheet1'); s1.insert(0, 'no', range(1, len(s1) + 1))
    s2 = pd.read_excel(f, sheet_name='Sheet2', header=None)
    last, t0 = [], []
    for i in range(s2.shape[1] // 2):
        d = s2.iloc[:, [2 * i, 2 * i + 1]].dropna().astype(float).values
        if d[0, 0] > 0: d = np.vstack([[0, 0], d])
        last.append(float(d[-1, 1]))
        t0.append(float(np.interp(np.exp(-1), d[:, 1], d[:, 0])) if d[-1, 1] > np.exp(-1) else np.nan)
    s1['complete'] = np.array(last) >= 0.9
    s1['T0'] = t0
    s1 = s1[~s1.no.isin(DROP.get(metal, []) + _extra_drop(folder))]
    s1 = s1.sort_values('no', ignore_index=True)          # the order of the rows in Chains_predictions.csv
    if 'metal_type' in s1.columns:
        s1['metal'] = s1.metal_type.map(lambda v: 'Cd' if abs(v - 1.69) < 1e-6 else 'Pb')
    else:
        s1['metal'] = metal.upper()[:2].replace('CD', 'Cd').replace('PB', 'Pb')
    return s1[['no', 'complete', 'metal', 'T0']]


def per_curve(P, S):
    chains = sorted({c.split('_', 1)[1] for c in P.columns if c.startswith('T_')})
    P = P.merge(S, left_on='row', right_index=True)
    # safety check of the row alignment: the true T of a row must be close to the time at which the RAW curve of that experiment reaches 1/e
    ok = P.dropna(subset=['T0'])
    ok = ok[ok['T'] > 0]
    med = float(np.median(np.abs(ok['T0'] - ok['T']) / ok['T']))
    print(f'  [row-alignment check] median |T0(raw curve) - T(fit)| / T = {med:.3f}', '(OK)' if med < 0.25 else '(WARNING: rows do not match the experiments!)')
    if med >= 0.25:
        raise SystemExit('row alignment check failed')
    rows = []
    for ch in chains:
        for _, r in P.iterrows():
            Kt, Tt, at, bt = r.K, r['T'], r.a, r.b
            Kp, Tp, ap, bp = max(r['K_' + ch], 1e-6), r['T_' + ch], max(r['a_' + ch], 1e-6), max(r['b_' + ch], 1e-6)
            o = dict(chain=ch, row=int(r.row), no=int(r.no), split=r.split, complete=bool(r.complete), metal=r.metal)
            for nm, f, tr_, pr_, inv in (('Gompertz', G, (Kt, Tt), (Kp, Tp), lambda C: tG(C, Kt, Tt)),
                                         ('DoseResponse', D, (at, bt), (ap, bp), lambda C: tD(C, at, bt))):
                tg = np.linspace(0, inv(0.99), 200)
                y, yp = f(tg, *tr_), f(tg, *pr_)
                o[f'R2_{nm}'] = r2_score(y, yp)
                o[f'MAE_C_{nm}'] = float(np.abs(y - yp).mean())
                for lev in (0.05, 0.95):
                    t_true = inv(lev)
                    t_pred = tG(lev, *pr_) if nm == 'Gompertz' else tD(lev, *pr_)
                    o[f'relerr_t{int(lev * 100):02d}_{nm}'] = (t_pred - t_true) / t_true if t_true > 0 else np.nan
            rows.append(o)
    return pd.DataFrame(rows)


def summarize(C):
    out = []
    for (ch, sp), d0 in C.groupby(['chain', 'split']):
        for gname, gsel in (('all', slice(None)), ('complete', True), ('incomplete', False)):
            d1 = d0 if gname == 'all' else d0[d0.complete == gsel]
            for mname in ['all'] + sorted(d1.metal.unique()):
                d = d1 if mname == 'all' else d1[d1.metal == mname]
                if len(d) < 1:
                    continue
                row = dict(chain=ch, split=sp, curves=gname, metal=mname, n=len(d))
                for nm in ('Gompertz', 'DoseResponse'):
                    r2 = d[f'R2_{nm}']
                    row[f'median_R2_{nm}'] = r2.median()
                    row[f'pct_R2>=0.8_{nm}'] = 100 * (r2 >= 0.8).mean()
                    for lo, hi, c in CATS:
                        row[f'pct_{c.replace(" ", "")}_{nm}'] = 100 * ((r2 >= lo) & (r2 < hi)).mean()
                    row[f'median_MAE_C_{nm}'] = d[f'MAE_C_{nm}'].median()
                    for t in ('t05', 't95'):
                        e = d[f'relerr_{t}_{nm}'].abs()
                        row[f'median_abs_relerr_{t}_{nm}'] = e.median()
                        row[f'pct_{t}_within50_{nm}'] = 100 * (e <= 0.5).mean()
                out.append(row)
    return pd.DataFrame(out).round(3)


def process(folder):
    S = sample_table(folder)
    allsum = []
    for rd in sorted(glob.glob(os.path.join(folder, 'run_*'))):
        f = os.path.join(rd, 'Chains_predictions.csv')
        if not os.path.exists(f):
            continue
        P = pd.read_csv(f)
        if len(P) != len(S):
            print(f'WARNING {rd}: {len(P)} curves in Chains_predictions but {len(S)} samples in the data file - skipped'); continue
        C = per_curve(P, S)
        C.round(4).to_csv(os.path.join(rd, 'curve_metrics_per_curve.csv'), index=False)
        sm = summarize(C)
        sm.to_csv(os.path.join(rd, 'curve_metrics_summary.csv'), index=False)
        sm.insert(0, 'variant', os.path.basename(rd)[4:]); sm.insert(0, 'folder', os.path.basename(os.path.abspath(folder)))
        allsum.append(sm)
        print('curve metrics written in', rd)
    return pd.concat(allsum, ignore_index=True) if allsum else pd.DataFrame()


if __name__ == '__main__':
    folders = sys.argv[1:] or ['.']
    for f in folders:
        process(f)
