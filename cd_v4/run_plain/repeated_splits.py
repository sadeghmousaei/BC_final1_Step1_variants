"""
repeated_splits.py - robustness of the FINAL models over many random 80/20 splits (no new hyper-parameter search).

Run inside a run_<variant> folder (after Step 2 and Step 3) - run_everything.py does it automatically:
    python repeated_splits.py            (100 splits;  BC_SPLITS=30 python repeated_splits.py  for another number)

What is done: the hyper-parameters found by Optuna in Step 2/3 (tuning/<stage>_<model>.json) are kept FIXED.  For every
random_state 1..N the data are split 80/20 again (stratified by metal in the combined data), the four stage models of every chain
(XGBR, GBR, RF and BEST = the models selected in Step 2/3) are re-fitted on the train part and tested on the test part.
K uses the predicted T and a uses the predicted b, exactly as in the chains of Step 3 (the models are trained with the TRUE T and b).
The Step-1 curve completion (df_coeff.pkl) is the same in all splits.
Written:
    Repeated_splits_raw.csv       one row per split and chain
    Repeated_splits_summary.csv   median, Q1, Q3, mean, std, min, max over the splits
    Repeated_splits_boxplot.png   R2 of T, K, b, a and the curve R2 of the BEST chain over the splits
"""
import os, sys, json, time
sys.path.insert(0, os.getcwd())
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bc_common import (F10, FK, FA, FAMS, TEST_SIZE, SPLIT_SEED, TARGET_MODE, build, load_scores, select_best)

N_SPLITS = int(os.environ.get('BC_SPLITS', '100'))
RENAME = {'ph_sol': 'pH', 'initial_concentration': 'InitC', 'flowrate': 'FlowR', 'pyrolysis_temp': 'PTemp', 'pyrolysis_time': 'PTime',
          'S_Bet': 'SBet', 'particle_size': 'PSize', 'bc_weight': 'SW', 'col_d': 'ColD', 'col_h': 'ColH'}


def G(t, K, T): return np.exp(-np.exp((T - t) / K))
def D(t, a, b): return 1 - 1 / (1 + (t / b) ** a)
def tG(C, K, T): return T - K * np.log(-np.log(C))
def tD(C, a, b): return b * (C / (1 - C)) ** (1 / a)


def load_df():
    m = pd.read_pickle('df_coeff.pkl').reset_index(drop=True)
    cols = list(RENAME) + (['metal_type'] if 'metal_type' in m.columns else []) + ['a', 'b', 'K', 'T']
    return m[cols].rename(columns=RENAME)


df = load_df()
S = load_scores()
BEST = {p: select_best(S[p]) for p in 'TKba'}
CHAINS = {f: {p: f for p in 'TKba'} for f in FAMS}
CHAINS['BEST'] = dict(BEST)
PARAMS = {(p, f): json.load(open(f'tuning/{p}_{f}.json'))['best_params'] for p in 'TKba' for f in FAMS}


def curve_stats(d_te, T_hat, K_hat, b_hat, a_hat):
    out = {k: [] for k in ('R2_G', 'R2_D', 'MAE_G', 'MAE_D', 'e05_G', 'e95_G', 'e05_D', 'e95_D')}
    for i in range(len(d_te)):
        Kt, Tt, at, bt = d_te['K'].iloc[i], d_te['T'].iloc[i], d_te['a'].iloc[i], d_te['b'].iloc[i]
        Kp, Tp, ap, bp = max(K_hat[i], 1e-6), T_hat[i], max(a_hat[i], 1e-6), max(b_hat[i], 1e-6)
        for nm, f, tr_, pr_, inv_t, inv_p in (('G', G, (Kt, Tt), (Kp, Tp), lambda C: tG(C, Kt, Tt), lambda C: tG(C, Kp, Tp)),
                                              ('D', D, (at, bt), (ap, bp), lambda C: tD(C, at, bt), lambda C: tD(C, ap, bp))):
            tg = np.linspace(0, inv_t(0.99), 200)           # the same kind of grid for every curve
            y, yp = f(tg, *tr_), f(tg, *pr_)
            out[f'R2_{nm}'].append(r2_score(y, yp)); out[f'MAE_{nm}'].append(float(np.abs(y - yp).mean()))
            for lev, key in ((0.05, 'e05'), (0.95, 'e95')):
                tt = inv_t(lev); out[f'{key}_{nm}'].append(abs(inv_p(lev) - tt) / tt if tt > 0 else np.nan)
    return out


def one_split(seed):
    idx = np.arange(len(df))
    strat = df['metal_type'] if 'metal_type' in df.columns and df['metal_type'].nunique() > 1 else None
    tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=seed, stratify=strat)
    d_tr, d_te = df.iloc[tr], df.iloc[te]
    M = {}
    for f in FAMS:
        M[('T', f)] = build(f, PARAMS[('T', f)], stage='T').fit(d_tr[F10], d_tr['T'])
        M[('b', f)] = build(f, PARAMS[('b', f)], stage='b').fit(d_tr[F10], d_tr['b'])
        M[('K', f)] = build(f, PARAMS[('K', f)], stage='K').fit(d_tr[FK], d_tr['K'])       # trained with the true T
        M[('a', f)] = build(f, PARAMS[('a', f)], stage='a').fit(d_tr[FA], d_tr['a'])       # trained with the true b
    rows = []
    for cname, picks in CHAINS.items():
        T_hat = M[('T', picks['T'])].predict(d_te[F10]); b_hat = M[('b', picks['b'])].predict(d_te[F10])
        XK = d_te[FK].copy(); XK['T'] = T_hat; K_hat = M[('K', picks['K'])].predict(XK)
        Xa = d_te[FA].copy(); Xa['b'] = b_hat; a_hat = M[('a', picks['a'])].predict(Xa)
        cs = curve_stats(d_te, T_hat, K_hat, b_hat, a_hat)
        row = dict(split_seed=seed, chain=cname, n_test=len(te),
                   R2_T=r2_score(d_te['T'], T_hat), R2_K=r2_score(d_te['K'], K_hat), R2_b=r2_score(d_te['b'], b_hat), R2_a=r2_score(d_te['a'], a_hat))
        for nm, label in (('G', 'Gompertz'), ('D', 'DoseResponse')):
            r2 = np.array(cs[f'R2_{nm}'])
            row[f'median_curve_R2_{label}'] = float(np.median(r2))
            row[f'pct_curve_R2>=0.8_{label}'] = 100 * float((r2 >= 0.8).mean())
            row[f'median_MAE_C_{label}'] = float(np.median(cs[f'MAE_{nm}']))
            row[f'median_relerr_t05_{label}'] = float(np.nanmedian(cs[f'e05_{nm}']))
            row[f'median_relerr_t95_{label}'] = float(np.nanmedian(cs[f'e95_{nm}']))
        rows.append(row)
    return rows


if __name__ == '__main__':
    t0 = time.time()
    n_jobs = int(os.environ.get('BC_JOBS', '-1'))
    print(f'variant: {TARGET_MODE} | samples: {len(df)} | splits: {N_SPLITS} | best models: {BEST}')
    # check: the same split as in Step 2/3 must give the same R2 as the chains table of Step 3
    chk = pd.DataFrame(one_split(SPLIT_SEED))
    if os.path.exists('Chains_parameters.csv'):
        cp = pd.read_csv('Chains_parameters.csv')
        for ch in ('BEST',):
            c = cp[cp.chain == ch].set_index('parameter')
            r = chk[chk.chain == ch].iloc[0]
            diff = max(abs(float(c.loc[p, 'R2_test']) - float(r[f'R2_{p}'])) for p in 'TKba')
            print(f'[check] split {SPLIT_SEED} (Step 2/3 split): max |R2_test(chains table) - R2_test(here)| = {diff:.4f}', '(OK)' if diff < 1e-3 else '(WARNING: differs)')
    res = Parallel(n_jobs=n_jobs)(delayed(one_split)(s) for s in range(1, N_SPLITS + 1))
    raw = pd.DataFrame([r for rows in res for r in rows])
    raw.round(5).to_csv('Repeated_splits_raw.csv', index=False)
    cols = [c for c in raw.columns if c not in ('split_seed', 'chain', 'n_test')]
    q = raw.groupby('chain')[cols]
    summ = pd.concat({'median': q.median(), 'Q1': q.quantile(.25), 'Q3': q.quantile(.75), 'mean': q.mean(), 'std': q.std(),
                      'min': q.min(), 'max': q.max()}, names=['statistic']).reset_index()
    summ.insert(1, 'n_splits', N_SPLITS)
    summ.round(4).to_csv('Repeated_splits_summary.csv', index=False)
    print(summ[summ.statistic == 'median'].round(3).to_string(index=False))
    b = raw[raw.chain == 'BEST']
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    ax[0].boxplot([b[f'R2_{p}'] for p in 'TKba'], showfliers=False); ax[0].set_xticklabels(['T', 'K', 'b', 'a'])
    ax[0].set_ylabel('R$^2$ (test), BEST chain'); ax[0].set_title(f'parameters, {N_SPLITS} random splits'); ax[0].axhline(0, color='grey', lw=.6)
    ax[1].boxplot([b['median_curve_R2_Gompertz'], b['median_curve_R2_DoseResponse']], showfliers=False); ax[1].set_xticklabels(['Gompertz', 'Dose-Response'])
    ax[1].set_ylabel('median curve R$^2$ per split'); ax[1].set_title('curves (common time grid)'); ax[1].axhline(0, color='grey', lw=.6)
    plt.tight_layout(); plt.savefig('Repeated_splits_boxplot.png'); plt.close('all')
    print(f'done in {(time.time() - t0) / 60:.1f} min')
