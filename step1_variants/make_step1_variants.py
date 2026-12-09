"""
make_step1_variants.py - builds three copies of the Cd folder that differ ONLY in how the incomplete curves are handled in Step 1.

    python make_step1_variants.py                 # makes cd_v2, cd_v3, cd_v4 next to this file (cd/ is not touched)
    python run_everything.py --dirs cd_v2 cd_v3 cd_v4        # runs them (about 1 hour each; Step 1 tuning is copied from cd/)
    python compare_step1_variants.py              # table: main run (cd) and the three variants side by side

variants
    cd     (main run, already done)  an incomplete curve (last C/C0 < 0.9) keeps only its times at C/C0 = 0 ... 0.30 and
                                     the four times t(0.80), t(0.85), t(0.90), t(1.00) are predicted
    cd_v2  per-curve completion      the observed part of every incomplete curve is kept, and only the levels ABOVE its last
                                     observed C/C0 are predicted (e.g. a curve that stops at 0.85 gets 0.90 and 1.00 only);
                                     the predicted times are forced to be later than the last observed time
    cd_v3  v2 + curves that stop below C/C0 = 0.5 are removed from the study
    cd_v4  all incomplete curves (last C/C0 < 0.9) are removed from the study (only the complete curves are used)
Everything else (features, models, Optuna trials, seeds, selection rule, 80/20 split rule) is identical.
"""
import os, json, shutil, re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'cd')
VARIANTS = {            # folder: (BC_TAIL, BC_MIN_LAST_C)
    'cd_v2': ('1', '0'),
    'cd_v3': ('1', '0.5'),
    'cd_v4': ('0', '0.9'),
}

OLD_DROP = "my_df = my_df[~my_df['no'].isin(DROP_SAMPLES)]"
NEW_DROP = """_VAR = json.load(open('variant_env.json'))                  # settings of this variant (written by make_step1_variants.py)
MIN_LAST_C = float(_VAR['BC_MIN_LAST_C'])                   # curves whose last C/C0 is below this value are removed (0 = none)
_lastC = {int(r['no']): float(r['BC']['C'].iloc[-1]) for _, r in my_df.iterrows()}
DROP_SAMPLES = list(DROP_SAMPLES) + [n for n, v in _lastC.items() if v < MIN_LAST_C]
json.dump([int(n) for n in DROP_SAMPLES], open('extra_drop.json', 'w'))   # read by curve_metrics.py / observed_points_metrics.py
my_df = my_df[~my_df['no'].isin(DROP_SAMPLES)]"""

OLD_DF = """DF=[]
for i in range(0, Features_wc.shape[0]):
    add_point=pd.DataFrame({'t': Features_wc.iloc[i], 'C': C})
    DF.append(add_point)"""
NEW_DF = """DF=[]
TAIL = json.load(open('variant_env.json'))['BC_TAIL'] == '1'
for i in range(0, Features_wc.shape[0]):
    if not TAIL:
        add_point=pd.DataFrame({'t': Features_wc.iloc[i], 'C': C})
    else:
        # per-curve completion: keep the observed part, predict only the levels above the last observed C/C0
        d_i = mod_BC_target[i]                                   # observed curve resampled on C = 0, 0.01, ... (extrapolated beyond its last point)
        last_c = float(BC_target[i]['C'].iloc[-1])
        keep = d_i[d_i['C'] <= last_c + 1e-9]
        t_last = float(keep['t'].iloc[-1])
        # Step-1 curve predicted for this experiment: times at C = 0 ... 0.30 (observed) and at 0.80, 0.85, 0.90, 1.00 (predicted)
        c_hat = np.array([k / 100 for k in range(31)] + [0.80, 0.85, 0.90, 1.00])
        t_hat = Features_wc.iloc[i][['C' + str(k) for k in range(31)] + ['C80', 'C85', 'C90', 'C100']].to_numpy(dtype=float)
        t_hat_last = float(np.interp(last_c, c_hat, t_hat))
        lv_t, lv_c = [], []
        t_prev = t_last
        for lev in (0.80, 0.85, 0.90, 1.00):
            if lev > last_c + 1e-9:
                # the predicted increase of time from the last observed C/C0 to this level is added to the last observed time
                t_new = max(t_last + (float(np.interp(lev, c_hat, t_hat)) - t_hat_last), t_prev * (1 + 1e-6) + 1e-9)
                lv_t.append(t_new); lv_c.append(lev); t_prev = t_new
        add_point = pd.concat([keep[['t', 'C']], pd.DataFrame({'t': lv_t, 'C': lv_c})], ignore_index=True)
    DF.append(add_point)"""


def patch_step1(path_in, path_out, tail, min_last):
    nb = json.load(open(path_in, encoding='utf-8'))
    n1 = n2 = 0
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        src = ''.join(c['source'])
        if OLD_DROP in src:
            src = src.replace(OLD_DROP, NEW_DROP); n1 += 1
        if OLD_DF in src:
            src = src.replace(OLD_DF, NEW_DF); n2 += 1
        c['source'] = src.splitlines(keepends=True)
    assert n1 == 1 and n2 == 1, f'the Step 1 notebook was not recognised (drop cell: {n1}, curve cell: {n2}); it must be the one of this study'
    json.dump(nb, open(path_out, 'w', encoding='utf-8'), indent=1)


def main():
    if not os.path.isdir(SRC):
        raise SystemExit('folder cd/ not found next to this file')
    for name, (tail, min_last) in VARIANTS.items():
        dst = os.path.join(HERE, name)
        os.makedirs(os.path.join(dst, 'tuning'), exist_ok=True)
        for fn in ('Step2_Gompertz_prediction.ipynb', 'Step3_Dose_Response.ipynb', 'plot_df.ipynb', 'bc_common.py') + tuple(
                f for f in os.listdir(SRC) if f.startswith('semifinal') and f.endswith('.xlsx')):
            shutil.copy(os.path.join(SRC, fn), os.path.join(dst, fn))
        # Step 1 tuning only depends on the complete curves (identical in all variants): reuse it, so that Step 1 is fast
        tdir = os.path.join(SRC, 'tuning')
        if os.path.isdir(tdir):
            for fn in os.listdir(tdir):
                if fn.startswith('C_'):
                    shutil.copy(os.path.join(tdir, fn), os.path.join(dst, 'tuning', fn))
        patch_step1(os.path.join(SRC, 'Step1_data_preparation.ipynb'), os.path.join(dst, 'Step1_data_preparation.ipynb'), tail, min_last)
        # the two settings of the variant are read by the Step 1 notebook from this small file
        open(os.path.join(dst, 'variant_env.json'), 'w').write(json.dumps({'BC_TAIL': tail, 'BC_MIN_LAST_C': min_last}))
        print('made', name, '| tail completion:', tail, '| remove curves ending below:', min_last)
    print('next:  python run_everything.py --dirs cd_v2 cd_v3 cd_v4')


if __name__ == '__main__':
    main()
