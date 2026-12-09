"""
compare_step1_variants.py - main run (cd) and the Step-1 variants (cd_v2, cd_v3, cd_v4) side by side.

    python compare_step1_variants.py        ->  comparison/step1_variants.csv  and  comparison/step1_variants.xlsx

Per folder and variant (plain / log) it reports, for the BEST chain:
  * main split (80/20, seed 71): number of curves and the median curve R2 (dose-response, Gompertz) of the TEST curves,
    for all test curves and for the COMPLETE test curves only (these are real curves; the tails of incomplete curves are partly predicted);
    the same for the training curves
  * 100 random splits: median R2 of T, K, b, a and median curve R2 (all curves of the split)
Read it with care: cd_v3 and cd_v4 remove curves, so their random split puts different curves in the test part; a difference
smaller than the spread between splits (IQR in repeated splits) is not a real difference.
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDERS = [('cd', 'main (as now)'), ('cd_v2', 'v2: complete each curve after its last point'),
           ('cd_v3', 'v3: v2 + remove curves ending below 0.5'), ('cd_v4', 'v4: remove all incomplete curves')]


def main():
    rows = []
    for folder, label in FOLDERS:
        for v in ('plain', 'log'):
            rd = os.path.join(HERE, folder, f'run_{v}')
            f1 = os.path.join(rd, 'curve_metrics_summary.csv')
            if not os.path.exists(f1):
                continue
            c = pd.read_csv(f1)
            c = c[(c.chain == 'BEST') & (c.metal == 'all')]
            rec = {'folder': folder, 'what': label, 'variant': v}
            for split in ('test', 'train'):
                for kind in ('all', 'complete'):
                    r = c[(c.split == split) & (c.curves == kind)]
                    if len(r):
                        r = r.iloc[0]
                        rec[f'{split}_{kind}_n'] = int(r.n)
                        rec[f'{split}_{kind}_R2_DoseResp'] = round(float(r.median_R2_DoseResponse), 3)
                        rec[f'{split}_{kind}_R2_Gompertz'] = round(float(r.median_R2_Gompertz), 3)
            f2 = os.path.join(rd, 'Repeated_splits_summary.csv')
            if os.path.exists(f2):
                s = pd.read_csv(f2)
                s = s[(s.statistic == 'median') & (s.chain == 'BEST')]
                if len(s):
                    s = s.iloc[0]
                    for k in ('R2_T', 'R2_K', 'R2_b', 'R2_a', 'median_curve_R2_DoseResponse', 'median_curve_R2_Gompertz'):
                        rec['100splits_' + k] = round(float(s[k]), 3)
            rows.append(rec)
    if not rows:
        print('no results found (run run_everything.py --dirs cd_v2 cd_v3 cd_v4 first)'); return
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, 'comparison'), exist_ok=True)
    out.to_csv(os.path.join(HERE, 'comparison', 'step1_variants.csv'), index=False)
    try:
        out.to_excel(os.path.join(HERE, 'comparison', 'step1_variants.xlsx'), index=False)
    except Exception as e:
        print('xlsx not written:', e)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 50)
    print(out.T.to_string())


if __name__ == '__main__':
    main()
