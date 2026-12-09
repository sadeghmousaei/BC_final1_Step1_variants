"""
run_everything.py - ONE command that runs the whole study for the three datasets (pb, cd, all), unattended.

    python run_everything.py                    # everything (pb, cd, all) - several hours
    python run_everything.py --dirs all         # only one dataset (also: --dirs pb cd)
    python run_everything.py --quick            # 10 Optuna trials and 5 splits: only to test that nothing crashes
    python run_everything.py --variants plain   # only one variant            --trials 100  --splits 100
    python run_everything.py --force            # search the hyper-parameters again (ignore saved tuning results)

For every dataset folder  <ds> = pb / cd / all  it runs
    Step 1                                         (only once; skipped if its results exist)
    for every variant (plain, log):
        Step 2 (Gompertz), Step 3 (Dose-Response)  -> <ds>/run_<variant>/
        observed_points_metrics.py  curves against the raw experimental points (R2, MAE, RMSE)
        curve_metrics.py        fair curve accuracy (same time grid for every curve, MAE of C/C0, breakthrough/exhaustion-time errors)
        repeated_splits.py      the final models on 100 random 80/20 splits (no new search): median and IQR of R2
        SHAP figures + mean|SHAP| tables           -> <ds>/run_<variant>/shap/   (made inside Step 2/3)
        a copy of the Step 1 results               -> <ds>/run_<variant>/step1_outputs/
    plot_df (box plot and description of the data) -> <ds>/data_plot/
and at the end  compare_results.py  ->  comparison/comparison_all.xlsx  (all datasets and variants side by side).
A hyper-parameter search that is finished is never repeated: after an interruption run the same command again.
Logs: <ds>/run_<variant>/logs/*.log   Summary: run_summary.txt
"""
import os, sys, re, json, time, shutil, subprocess, argparse, datetime, platform, filecmp

HERE = os.path.dirname(os.path.abspath(__file__))
STEP1, STEP2, STEP3, PLOT = 'Step1_data_preparation', 'Step2_Gompertz_prediction', 'Step3_Dose_Response', 'plot_df'
DATASETS = ['pb', 'cd', 'all']
CODE_FILES = {STEP1 + '.ipynb', STEP2 + '.ipynb', STEP3 + '.ipynb', PLOT + '.ipynb', 'bc_common.py', 'README_FA.md'}

ap = argparse.ArgumentParser()
ap.add_argument('--dirs', nargs='+', default=None)
ap.add_argument('--variants', nargs='+', default=['plain', 'log'])
ap.add_argument('--trials', type=int, default=None)
ap.add_argument('--splits', type=int, default=None)
ap.add_argument('--quick', action='store_true')
ap.add_argument('--force', action='store_true')
ap.add_argument('--redo-step1', action='store_true')
ap.add_argument('--jobs', type=int, default=-1)
args = ap.parse_args()


def keep_awake():
    try:
        if platform.system() == 'Windows':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
        elif platform.system() == 'Darwin':
            subprocess.Popen(['caffeinate', '-i', '-w', str(os.getpid())])
    except Exception as e:
        print('could not prevent sleep:', e)


def notebook_to_script(nb_path, py_path):
    nb = json.load(open(nb_path, encoding='utf-8'))
    out = []
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        src = ''.join(c['source'])
        src = '\n'.join(l for l in src.splitlines() if not l.lstrip().startswith(('%', '!')))
        # the notebooks hard-code VARIANT / trials / cores in their SETUP cell: here the runner's values must win
        src = re.sub(r"^VARIANT\s*=\s*['\"]\w+['\"]", "VARIANT = os.environ.get('BC_VARIANT', 'plain')", src, flags=re.M)
        src = re.sub(r"^os\.environ\['BC_TRIALS'\]\s*=.*$", "pass", src, flags=re.M)
        src = re.sub(r"^os\.environ\['BC_JOBS'\]\s*=.*$", "pass", src, flags=re.M)
        out.append('# ---- cell ----\n' + src + '\n')
    body = "if __name__ == '__main__':\n" + '\n'.join(('    ' + l if l.strip() else l) for l in '\n'.join(out).splitlines()) + '\n'
    open(py_path, 'w', encoding='utf-8').write(body)


def same_results(a, b):
    fa, fb = os.path.join(a, 'scores_all.json'), os.path.join(b, 'scores_all.json')
    return os.path.exists(fa) and os.path.exists(fb) and filecmp.cmp(fa, fb, shallow=False)


def main():
    dirs = [os.path.join(HERE, d) for d in (args.dirs or DATASETS) if os.path.exists(os.path.join(HERE, d, STEP2 + '.ipynb'))]
    if not dirs:
        print('no dataset folder (pb / cd / all) with the Step notebooks found next to this file'); return
    keep_awake()
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONIOENCODING='utf-8', BC_JOBS=str(args.jobs))
    if args.quick: env['BC_QUICK'] = '1'
    env['BC_TRIALS'] = str(args.trials or (10 if args.quick else 100))
    env['BC_SPLITS'] = str(args.splits or (5 if args.quick else 100))
    if args.force: env['BC_FORCE'] = '1'
    summary, t_all = [], time.time()

    def run(cwd, cmd, tag, logname, env_extra=None, cleanup=None):
        e = dict(env, **(env_extra or {}))
        t0 = time.time()
        print(f'\n===== {datetime.datetime.now():%Y-%m-%d %H:%M:%S}  START {tag}', flush=True)
        os.makedirs(os.path.join(cwd, 'logs'), exist_ok=True)
        with open(os.path.join(cwd, 'logs', logname + '.log'), 'w', encoding='utf-8') as log:
            p = subprocess.Popen(cmd, cwd=cwd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            for line in p.stdout:
                log.write(line); log.flush()
                if line.startswith(('[', 'train', 'test', 'CV', 'Traceback', 'WARNING', 'done', 'variant')) or 'Error' in line:
                    print('   ' + line.rstrip()[:200], flush=True)
            p.wait()
        ok = p.returncode == 0
        dt = time.time() - t0
        summary.append((tag, 'OK' if ok else 'FAILED (see logs/)', dt))
        print(f'===== {datetime.datetime.now():%H:%M:%S}  {tag}: {"OK" if ok else "FAILED"}  ({dt / 60:.1f} min)', flush=True)
        if cleanup:
            try: os.remove(cleanup)
            except OSError: pass
        return ok

    def run_nb(cwd, nb_folder, step, tag, env_extra=None):
        py = os.path.join(cwd, '_run_' + step + '.py')
        notebook_to_script(os.path.join(nb_folder, step + '.ipynb'), py)
        return run(cwd, [sys.executable, '-u', py], tag, step, env_extra, cleanup=py)

    for folder in dirs:
        ds = os.path.basename(folder)
        # ---- Step 1 (once)
        if args.redo_step1 or not os.path.exists(os.path.join(folder, 'step1_winner.json')):
            if not run_nb(folder, folder, STEP1, f'{ds}/{STEP1}'):
                summary.append((f'{ds}/rest', 'SKIPPED (Step 1 failed)', 0)); continue
        else:
            summary.append((f'{ds}/{STEP1}', 'already done (kept)', 0))
        plain, logd = os.path.join(folder, 'run_plain'), os.path.join(folder, 'run_log')
        if same_results(plain, logd):
            print(f'[{ds}] run_log is identical to run_plain (the log variant was not really run) -> deleted, will be redone')
            shutil.rmtree(logd, ignore_errors=True)
        # ---- Step 2, Step 3, repeated splits for every variant
        for v in args.variants:
            vdir = os.path.join(folder, f'run_{v}')
            os.makedirs(vdir, exist_ok=True)
            for fn in ('bc_common.py', 'df_coeff.pkl', 'step1_winner.json', 'scores_all.json', 'criteria_report.csv'):
                src = os.path.join(folder, fn)
                if fn == 'bc_common.py' or not os.path.exists(os.path.join(vdir, fn)):
                    if os.path.exists(src): shutil.copy(src, os.path.join(vdir, fn))
            ok = True
            for s in (STEP2, STEP3):
                tag = f'{ds}/run_{v}/{s}'
                if not ok:
                    summary.append((tag, 'SKIPPED (a previous step failed)', 0)); continue
                ok = run_nb(vdir, folder, s, tag, {'BC_VARIANT': v})
            if ok:
                run(HERE, [sys.executable, 'curve_metrics.py', folder], f'{ds}/run_{v}/curve_metrics', f'curve_metrics_{ds}_{v}')
                run(HERE, [sys.executable, 'observed_points_metrics.py', folder], f'{ds}/run_{v}/observed_points', f'observed_points_{ds}_{v}')
                shutil.copy(os.path.join(HERE, 'repeated_splits.py'), os.path.join(vdir, 'repeated_splits.py'))
                run(vdir, [sys.executable, '-u', 'repeated_splits.py'], f'{ds}/run_{v}/repeated_splits', 'repeated_splits', {'BC_VARIANT': v})
            # a copy of the Step 1 results inside the variant folder (everything of one run in one place)
            dst = os.path.join(vdir, 'step1_outputs')
            os.makedirs(dst, exist_ok=True)
            for name in os.listdir(folder):
                if name in CODE_FILES or name.startswith(('run_', '_run_', 'data_plot', 'logs', '__pycache__', 'semifinal')) or name.endswith('.py'):
                    continue
                s_, d_ = os.path.join(folder, name), os.path.join(dst, name)
                try:
                    shutil.copytree(s_, d_, dirs_exist_ok=True) if os.path.isdir(s_) else shutil.copy(s_, d_)
                except Exception as ex:
                    print('copy of step-1 output failed:', name, ex)
        # ---- data description (after the steps)
        if os.path.exists(os.path.join(folder, PLOT + '.ipynb')):
            run_nb(folder, folder, PLOT, f'{ds}/{PLOT}')

    run(HERE, [sys.executable, 'compare_results.py'], 'compare_results', 'compare_results')
    txt = '\n'.join([f'{t:<55} {s:<45} {d / 60:6.1f} min' for t, s, d in summary] + [f'total: {(time.time() - t_all) / 60:.1f} min'])
    open(os.path.join(HERE, 'run_summary.txt'), 'w', encoding='utf-8').write(txt + '\n')
    print('\n' + txt)
    if platform.system() == 'Windows':
        try:
            import ctypes; ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        except Exception:
            pass


if __name__ == '__main__':
    main()
