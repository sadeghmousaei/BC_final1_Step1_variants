"""check_step1_order.py - are the completed curves of Step 1 physically ordered (t(C=0.3) < t80 < t85 < t90 < t100)?
Run in a dataset folder:  python check_step1_order.py pb   (or cd, all)"""
import sys, numpy as np, pandas as pd
for ds in (sys.argv[1:] or ['pb', 'cd', 'all']):
    df = pd.read_pickle(f'{ds}/df_coeff.pkl')
    bad, n = [], 0
    for _, r in df.iterrows():
        bc = r['Modified_BC']
        if len(bc) != 35: continue            # only the completed (incomplete) curves
        n += 1
        t = np.asarray(bc['t'], float)
        # points: ... t(C=0.3), t80, t85, t90, t100
        if not np.all(np.diff(t[-5:]) > 0): bad.append(int(r['no']))
    print(f'{ds}: completed curves = {n}, with a wrongly ordered t80/t85/t90/t100 = {len(bad)}  {bad}')
