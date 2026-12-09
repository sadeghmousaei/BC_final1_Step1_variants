"""
sensitivity_step1_order.py - how much do T, K, b, a change if the wrongly ordered Step-1 times are put in order?
Run in the BC_final root (next to pb/ cd/ all/):   python sensitivity_step1_order.py
Nothing is re-trained.  For every completed curve (35 points) whose last five times
t(C=0.30) < t80 < t85 < t90 < t100 are not increasing, the times are made non-decreasing (running maximum) and the
curve is fitted again exactly as in Step 1 (101 interpolated points, same bounds and start values).
Writes  <ds>/step1_order_sensitivity.csv  and prints a summary.
"""
import os, sys
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
from scipy.interpolate import interp1d
from sklearn.metrics import r2_score
import warnings; warnings.filterwarnings('ignore')

def Gompertz(t, K, T): return np.exp(-np.exp((T - t) / K))
def dose_response(t, a, b): return 1 - 1 / (1 + (t / b) ** a)

def fit(t, C):
    x = np.asarray(t, float); y = np.asarray(C, float)
    xi = np.linspace(x.min(), x.max(), 101)
    yi = interp1d(x, y, kind='linear')(xi)
    m = xi[np.argmin(abs(yi - 0.5))]
    pd_, _ = curve_fit(dose_response, xi, yi, bounds=[0, 1e8], method='trf', p0=[1, m])
    pg, _ = curve_fit(Gompertz, xi, yi, bounds=[0, 1e8], method='trf', p0=[0.1 * m, m])
    return dict(a=pd_[0], b=pd_[1], K=pg[0], T=pg[1],
                R2_DR=r2_score(yi, dose_response(xi, *pd_)), R2_G=r2_score(yi, Gompertz(xi, *pg)))

def fix_order(t):
    t = np.array(t, float)
    for i in range(1, len(t)):
        if t[i] <= t[i - 1]: t[i] = t[i - 1] + 1e-6 * abs(t[i - 1]) + 1e-9
    return t

for ds in ['pb', 'cd', 'all']:
    f = os.path.join(ds, 'df_coeff.pkl')
    if not os.path.exists(f): print(ds, ': no df_coeff.pkl'); continue
    df = pd.read_pickle(f).reset_index(drop=True)
    rows = []
    for i in range(len(df)):
        mb = df['Modified_BC'].iloc[i]
        if len(mb) != 35: continue
        t = np.asarray(mb['t'], float); C = np.asarray(mb['C'], float)
        tail = t[-5:]
        if np.all(np.diff(tail) > 0): continue
        t2 = t.copy(); t2[-5:] = fix_order(tail)
        new = fit(t2, C)
        r = dict(row=i, no=df['no'].iloc[i] if 'no' in df.columns else i)
        for p in ('T', 'K', 'b', 'a'):
            r[p + '_old'] = float(df[p].iloc[i]); r[p + '_new'] = new[p]
            r[p + '_change_%'] = 100 * (new[p] - r[p + '_old']) / abs(r[p + '_old'])
        r['R2_G_old'] = float(df['R2-Gompertz'].iloc[i]) if 'R2-Gompertz' in df.columns else np.nan
        r['R2_G_new'] = new['R2_G']
        r['tail_old'] = ' < '.join(f'{v:.4g}' for v in tail)
        r['tail_new'] = ' < '.join(f'{v:.4g}' for v in t2[-5:])
        rows.append(r)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(os.path.join(ds, 'step1_order_sensitivity.csv'), index=False)
    print(f'\n== {ds}: {len(out)} wrongly ordered curves of {len(df)}')
    if len(out):
        print(out[['row', 'no', 'T_change_%', 'K_change_%', 'b_change_%', 'a_change_%', 'R2_G_old', 'R2_G_new']].round(2).to_string(index=False))
        print('median |change| %:', {p: round(float(out[p + '_change_%'].abs().median()), 2) for p in 'TKba'},
              '| max:', {p: round(float(out[p + '_change_%'].abs().max()), 2) for p in 'TKba'})
