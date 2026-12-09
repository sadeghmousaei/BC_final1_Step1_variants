"""
paper_figures.py - makes the extra paper figures that the notebooks do not draw.
Run it from the BC_final1 root (the folder that contains cd/ pb/ all/):
    python paper_figures.py                 # defaults: dataset cd, variant log
    python paper_figures.py cd plain
Output: paper_figures/<dataset>_<variant>/
  Fig4_phi_charts.png        nested donut charts: share of curves in the four R2 classes (XGBR, GBR, RF; train/test; dose-response/Gompertz)
  Fig5a_shap_b.png ... Fig6b_shap_K.png   bar + beeswarm + violin SHAP plots of the selected model of each parameter side by side
  Fig1_data_boxplot.png, Fig2a/2b, Fig3a/3b, Fig7_repeated_splits.png   copies of the notebook figures under the paper's names
  FigS1_model_shapes.png, FigS2_capacity.png   theory figures of the two simplified models
Needs: numpy, pandas, matplotlib, pillow (all already installed with your environment) and the files written by run_everything.py.
The selected model of each parameter is read from Chains_parameters.csv (chain BEST), so nothing is typed by hand.
"""
import os, sys, shutil
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

ds = sys.argv[1] if len(sys.argv) > 1 else 'cd'
var = sys.argv[2] if len(sys.argv) > 2 else 'log'
R = os.path.join(ds, f'run_{var}')
O = os.path.join('paper_figures', f'{ds}_{var}'); os.makedirs(O, exist_ok=True)

# ---- Fig. 4: phi charts
c = pd.read_csv(os.path.join(R, 'curve_metrics_per_curve.csv'))
cols = {'Low': '#d9381e', 'Medium': '#f6a469', 'High': '#d5e26a', 'Very High': '#5fae5a'}
cls = lambda r: 'Low' if r < 0.6 else 'Medium' if r < 0.8 else 'High' if r < 0.9 else 'Very High'
fig, axs = plt.subplots(2, 2, figsize=(12, 11))
for j, (mod, name) in enumerate((('DoseResponse', 'Dose-response'), ('Gompertz', 'Gompertz'))):
    for i, sp in enumerate(('train', 'test')):
        ax = axs[i, j]
        for k, ch in enumerate(('XGBR', 'GBR', 'RF')):
            d = c[(c.chain == ch) & (c.split == sp)]['R2_' + mod].map(cls)
            sh = [(d == n).mean() * 100 for n in cols]
            r = 1.0 - 0.28 * k
            w, _ = ax.pie(sh, colors=list(cols.values()), radius=r, startangle=90, counterclock=False,
                          wedgeprops=dict(width=0.25, edgecolor='w'))
            ax.text(0, r - 0.14, ch, ha='center', va='center', fontsize=9, fontweight='bold')
            for s, wd in zip(sh, w):
                if s >= 4:
                    th = np.deg2rad((wd.theta1 + wd.theta2) / 2); rr = r - 0.125
                    ax.text(rr * np.cos(th), rr * np.sin(th), f'{s:.0f}%', ha='center', va='center', fontsize=7)
        ax.set_title(f'{name} accuracy in {sp} set', fontsize=11)
axs[0, 0].legend([plt.Rectangle((0, 0), 1, 1, color=v) for v in cols.values()], list(cols), loc='upper left',
                 bbox_to_anchor=(-0.05, 1.12), ncol=4, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(O, 'Fig4_phi_charts.png'), dpi=600); plt.close()

# ---- Figs. 5-6: SHAP triptychs of the selected (BEST) model of each parameter
cp = pd.read_csv(os.path.join(R, 'Chains_parameters.csv'))
best = cp[cp.chain == 'BEST'].set_index('parameter')['model'].to_dict()
def tri(p, out):
    m = best[p]
    ims = [Image.open(os.path.join(R, 'shap', f'{p}_{m}_{k}.png')).convert('RGB') for k in ('bar', 'beeswarm', 'violin')]
    h = 700; ims = [i.resize((int(i.width * h / i.height), h)) for i in ims]
    im = Image.new('RGB', (sum(i.width for i in ims), h), 'white'); x = 0
    for i in ims: im.paste(i, (x, 0)); x += i.width
    im.save(os.path.join(O, out)); print(p, '->', m, out)
for p, out in (('b', 'Fig5a_shap_b.png'), ('T', 'Fig5b_shap_T.png'), ('a', 'Fig6a_shap_a.png'), ('K', 'Fig6b_shap_K.png')):
    tri(p, out)

# ---- copies of notebook figures under the paper's names
for src, dst in ((f'{ds}/data_plot/Data_boxplot.png', 'Fig1_data_boxplot.png'), (f'{R}/b_errors.png', 'Fig2a_b_param.png'),
                 (f'{R}/T_errors.png', 'Fig2b_T_param.png'), (f'{R}/a_errors.png', 'Fig3a_a_param.png'),
                 (f'{R}/K_errors.png', 'Fig3b_K_param.png'), (f'{R}/Repeated_splits_boxplot.png', 'Fig7_repeated_splits.png')):
    if os.path.exists(src): shutil.copy(src, os.path.join(O, dst))
    else: print('missing:', src)

# ---- Fig. S1 and S2: shapes of the two simplified models and the capacity
gomp = lambda t, T, K: np.exp(-np.exp((T - t) / K))
dr = lambda t, b, a: 1 - 1 / (1 + (t / b) ** a)
t = np.linspace(0.01, 200, 4000)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for K in (5, 10, 20, 40): ax[0].plot(t, gomp(t, 100, K), label=f'K = {K}')
ax[0].plot([100], [np.exp(-1)], 'k*', ms=10); ax[0].set(title='Gompertz, T = 100', xlabel='t', ylabel='C/C0'); ax[0].legend()
for a in (1, 2, 4, 8): ax[1].plot(t, dr(t, 100, a), label=f'a = {a}')
ax[1].plot([100], [0.5], 'k*', ms=10); ax[1].set(title='Dose-response, b = 100', xlabel='t', ylabel='C/C0'); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(O, 'FigS1_model_shapes.png'), dpi=600); plt.close()
def cap(f, p1, p2):   # area above the curve until C/C0 = 0.99
    tt = np.linspace(0.01, 600, 6000); y = f(tt, p1, p2); end = np.argmax(y >= 0.99) if (y >= 0.99).any() else len(tt) - 1
    u = 1 - y[:end + 1]; x = tt[:end + 1]; return float(np.sum((u[1:] + u[:-1]) * np.diff(x)) / 2)   # trapezoid rule
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
Ts, Ks = np.linspace(20, 200, 40), np.linspace(2, 60, 40)
Z = np.array([[cap(gomp, T, K) for T in Ts] for K in Ks])
m = ax[0].contourf(Ts, Ks, Z, 20, cmap='viridis'); plt.colorbar(m, ax=ax[0], label='capacity ~ area above curve')
ax[0].set(title='Gompertz', xlabel='T', ylabel='K')
bs, as_ = np.linspace(20, 200, 40), np.linspace(1, 10, 40)
Z = np.array([[cap(dr, b, a) for b in bs] for a in as_])
m = ax[1].contourf(bs, as_, Z, 20, cmap='viridis'); plt.colorbar(m, ax=ax[1], label='capacity ~ area above curve')
ax[1].set(title='Dose-response', xlabel='b', ylabel='a')
plt.tight_layout(); plt.savefig(os.path.join(O, 'FigS2_capacity.png'), dpi=600); plt.close()
print('done ->', O)
