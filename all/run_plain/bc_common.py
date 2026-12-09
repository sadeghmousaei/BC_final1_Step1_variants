"""
bc_common.py  -  shared helper functions of the notebooks Step1 / Step2 / Step3
==============================================================================
Everything that is NOT part of the original notebooks' logic lives here, so the notebooks stay short and look like the
original ones.  Contents:
  * settings (split, cross-validation, number of Bayesian-optimisation trials)
  * Bayesian optimisation of hyper-parameters with Optuna (TPE sampler)
  * accuracy measures: R2 train / test / CV (pooled out-of-fold, repeated K-fold), MAE, ...
  * model selection rule (main) + alternative rules (only for the report 'criteria_report')
  * parity plots, SHAP plots, chains of models (T->K, b->a) and curve reconstruction

Settings can be changed by environment variables (used by run_all.py):  BC_TRIALS, BC_QUICK, BC_JOBS, BC_FORCE
"""
import os, json, time, hashlib, warnings
import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from sklearn.base import clone, BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import RepeatedKFold, cross_val_score, train_test_split
from sklearn.ensemble import GradientBoostingRegressor as GBR, RandomForestRegressor as RF
from sklearn.multioutput import MultiOutputRegressor
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
try:
    from xgboost import XGBRegressor as XGBR
except ImportError:                       # pragma: no cover
    XGBR = None
try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:                       # pragma: no cover
    optuna = None

FAMS = None  # filled below
# ============================================================== settings
TEST_SIZE        = 0.20          # train/test split 80/20 in ALL steps
SPLIT_SEED_STEP1 = 99            # random_state of the split in Step 1 (as in the original notebook)
SPLIT_SEED       = 71            # random_state of the split in Step 2 and Step 3 (as in the original notebooks)
MODEL_SEED       = 7             # random_state of the models
OPT_SEED         = 42            # seed of the Bayesian optimisation (TPE sampler)
CV_SPLITS        = 5             # K-fold cross-validation inside the TRAIN part (the test part is never used for tuning or selection)
CV_REPEATS_SEARCH = 2            # repeats of the K-fold during the search (objective of Optuna)
CV_REPEATS_FINAL  = 4            # repeats of the K-fold for the final CV score of each tuned model
CV_SEED_SEARCH   = 0
CV_SEED_FINAL    = 123
GAP_MAX          = 0.2           # selection rule: R2(train) - R2(CV) must not be larger than this
FAMILIES         = ['XGBR', 'GBR', 'RF']

FAMS = [f for f in FAMILIES if not (f == 'XGBR' and XGBR is None)]   # models that can be run here
if XGBR is None:
    print('WARNING: xgboost is not installed -> XGBR is skipped (pip install xgboost)')
_QUICK   = os.environ.get('BC_QUICK', '0') == '1'
N_TRIALS = int(os.environ.get('BC_TRIALS', '10' if _QUICK else '100'))      # Optuna evaluations per model
N_STARTUP = max(5, N_TRIALS // 5)                                            # random start of TPE
# TARGET VARIANT of Step 2 and Step 3 (set by run_all.py):
#   'plain' : T, K, b, a are predicted directly (as in the original notebooks)
#   'log'   : T and b are predicted as ln(1+T) and ln(1+b) and transformed back with exp (K and a stay plain)
# In BOTH variants the predictions are never lower than the smallest value seen in the training part ("clip": no negative T, b, K, a).
TARGET_MODE = os.environ.get('BC_VARIANT', 'plain')
LOG_STAGES  = ('T', 'b')
N_JOBS   = int(os.environ.get('BC_JOBS', '-1'))                              # CPU cores (folds are run in parallel)
FORCE    = os.environ.get('BC_FORCE', '0') == '1'                            # True: ignore saved tuning results
if _QUICK:
    CV_REPEATS_SEARCH = 1

os.makedirs('tuning', exist_ok=True)
os.makedirs('models', exist_ok=True)

# ============================================================== features of the stages (as in the original notebooks)
F10 = ['pH', 'InitC', 'FlowR', 'PTemp', 'PTime', 'SBet', 'PSize', 'SW', 'ColD', 'ColH', 'metal_type']   # combined data: + metal type
FK  = ['pH', 'InitC', 'FlowR', 'PTemp', 'PTime', 'SBet', 'PSize', 'SW', 'metal_type', 'T']
FA  = F10 + ['b']
STAGE_FEATURES = {'T': F10, 'K': FK, 'b': F10, 'a': FA}


def dose_response(t, a, b):
    return (1 - 1 / (1 + (t / b) ** (a)))


def Gompertz(t, K, T):
    return (np.exp(-1 * np.exp((1 / K) * (T - t))))


# ============================================================== search spaces (ranges of the former grid search, made ~20 % wider)
# ('name', 'int'|'float'|'log', low, high)  or  ('name', 'cat', [choices])
def space(family, multi=False):
    if family == 'XGBR':
        if multi:   # Step 1 (4 outputs)
            return [('n_estimators', 'int', 80, 700), ('learning_rate', 'log', 0.004, 0.15), ('max_depth', 'int', 2, 14),
                    ('min_child_weight', 'int', 1, 4), ('subsample', 'float', 0.35, 1.0), ('colsample_bytree', 'float', 0.25, 1.0),
                    ('reg_alpha', 'log', 0.005, 6.0), ('reg_lambda', 'log', 0.08, 25.0)]
        return [('n_estimators', 'int', 80, 1200), ('learning_rate', 'log', 0.004, 0.25), ('max_depth', 'int', 2, 14),
                ('min_child_weight', 'int', 1, 12), ('subsample', 'float', 0.35, 1.0), ('colsample_bytree', 'float', 0.4, 1.0),
                ('reg_alpha', 'log', 0.005, 6.0), ('reg_lambda', 'log', 0.08, 25.0)]
    if family == 'GBR':
        if multi:
            return [('loss', 'cat', ['squared_error', 'huber']), ('alpha', 'float', 0.05, 0.95), ('n_estimators', 'int', 40, 600),
                    ('learning_rate', 'log', 0.008, 0.15), ('max_depth', 'int', 1, 7), ('min_samples_leaf', 'int', 1, 12),
                    ('subsample', 'float', 0.6, 1.0)]
        return [('loss', 'cat', ['squared_error', 'huber']), ('alpha', 'float', 0.05, 0.95), ('n_estimators', 'int', 40, 300),
                ('learning_rate', 'log', 0.008, 0.25), ('max_depth', 'int', 1, 5), ('min_samples_leaf', 'int', 2, 25),
                ('subsample', 'float', 0.6, 1.0), ('max_features', 'cat', [None, 'sqrt', 0.5])]
    if family == 'RF':
        if multi:
            return [('n_estimators', 'int', 150, 1000), ('max_depth', 'cat', [5, 6, 8, 12, 16, None]), ('min_samples_leaf', 'int', 1, 8),
                    ('min_samples_split', 'int', 2, 12), ('max_features', 'cat', [1.0, 0.6, 'sqrt', 0.3]), ('bootstrap', 'cat', [True, False])]
        return [('n_estimators', 'int', 150, 1000), ('max_depth', 'cat', [3, 4, 6, 8, 12, 16, None]), ('min_samples_leaf', 'int', 1, 36),
                ('min_samples_split', 'int', 2, 8), ('max_features', 'cat', [1.0, 'sqrt', 0.7, 0.5]), ('bootstrap', 'cat', [True, False])]
    raise ValueError(family)


class PosTarget(BaseEstimator, RegressorMixin):
    """wraps a model: (optional) ln(1+y) transformation of the target and a lower limit of the predictions
       (= the smallest value of the training part, so a negative T, b, K or a is never predicted)."""
    def __init__(self, est, log=False):
        self.est = est
        self.log = log

    def fit(self, X, y):
        yv = np.asarray(y, dtype=float)
        self.lower_ = float(yv.min())
        self.est_ = clone(self.est).fit(X, np.log1p(yv) if self.log else yv)
        return self

    def predict(self, X):
        p = np.asarray(self.est_.predict(X), dtype=float)
        if self.log:
            p = np.expm1(np.clip(p, None, 50.0))
        return np.maximum(p, self.lower_)


def build(family, params, multi=False, stage=None):
    """the model with the given hyper-parameters (the fixed settings are those of the original notebooks)"""
    p = dict(params)
    if family == 'XGBR':
        if XGBR is None:
            raise ImportError('xgboost is not installed')
        est = XGBR(random_state=MODEL_SEED, tree_method='exact', base_score=0.5, n_jobs=1, **p)
    elif family == 'GBR':
        if p.get('loss') != 'huber':
            p.pop('alpha', None)
        est = GBR(random_state=MODEL_SEED, **p)
    elif family == 'RF':
        est = RF(random_state=MODEL_SEED, n_jobs=1, criterion='squared_error', **p)
    else:
        raise ValueError(family)
    if multi:
        return MultiOutputRegressor(est)
    if stage in ('T', 'K', 'b', 'a'):
        return PosTarget(est, log=(TARGET_MODE == 'log' and stage in LOG_STAGES))
    return est


# ============================================================== cross-validation (pooled out-of-fold R2)
def _take(A, idx):
    return A.iloc[idx] if hasattr(A, 'iloc') else np.asarray(A)[idx]


def oof_predictions(est, X, y, n_splits, n_repeats, seed, n_jobs=None):
    """K-fold repeated n_repeats times; returns a list (one per repeat) of out-of-fold predictions of ALL training samples"""
    n_jobs = N_JOBS if n_jobs is None else n_jobs
    splits = list(RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(np.arange(len(y))))

    def one(tr, te):
        m = clone(est).fit(_take(X, tr), _take(y, tr))
        return te, np.asarray(m.predict(_take(X, te)))
    res = Parallel(n_jobs=n_jobs)(delayed(one)(tr, te) for tr, te in splits)
    yv = np.asarray(y, dtype=float)
    outs = [np.zeros(yv.shape) for _ in range(n_repeats)]
    for k, (te, pr) in enumerate(res):
        outs[k // n_splits][te] = pr
    return outs


def pooled_r2(est, X, y, n_repeats=CV_REPEATS_SEARCH, seed=CV_SEED_SEARCH):
    """R2 of the out-of-fold predictions of all training samples together (mean over the repeats).
       More stable than the mean of the R2 of the individual folds (a fold with 10 samples and one extreme value gives R2 << 0)."""
    outs = oof_predictions(est, X, y, CV_SPLITS, n_repeats, seed)
    return float(np.mean([r2_score(np.asarray(y, dtype=float), o) for o in outs]))


def cv_metrics(est, X, y, n_repeats=CV_REPEATS_FINAL, seed=CV_SEED_FINAL):
    outs = oof_predictions(est, X, y, CV_SPLITS, n_repeats, seed)
    yv = np.asarray(y, dtype=float)
    r2 = float(np.mean([r2_score(yv, o) for o in outs]))
    mae = float(np.mean([mean_absolute_error(yv, o) for o in outs]))
    ylog = np.log1p(np.clip(yv, 0, None))
    r2log = float(np.mean([r2_score(ylog, np.log1p(np.clip(o, 0, None))) for o in outs]))
    return dict(r2_cv=r2, mae_cv=mae, r2_cv_log=r2log)


# ============================================================== Bayesian optimisation (Optuna, TPE)
def _suggest(trial, sp):
    p = {}
    for name, kind, *r in sp:
        if name == 'alpha' and p.get('loss') != 'huber':
            continue                                   # alpha belongs to the huber loss only
        if kind == 'int':
            p[name] = trial.suggest_int(name, r[0], r[1])
        elif kind == 'float':
            p[name] = trial.suggest_float(name, r[0], r[1])
        elif kind == 'log':
            p[name] = trial.suggest_float(name, r[0], r[1], log=True)
        else:
            p[name] = trial.suggest_categorical(name, r[0])
    return p


def _fingerprint(tag, family, X, y, multi):
    stage = None if multi else tag.split('_')[0]
    h = hashlib.md5()
    h.update(np.asarray(X, dtype=float).tobytes()); h.update(np.asarray(y, dtype=float).tobytes())
    h.update(repr((tag, family, multi, TARGET_MODE if stage in LOG_STAGES else 'plain', space(family, multi), N_TRIALS, CV_SPLITS, CV_REPEATS_SEARCH, CV_SEED_SEARCH, OPT_SEED)).encode())
    return h.hexdigest()


def tune(tag, family, Xtr, ytr, multi=False):
    """Bayesian optimisation (Optuna TPE) of the hyper-parameters of one model.
       Objective = pooled out-of-fold R2 of a repeated K-fold on the TRAIN part only.
       The result is saved in tuning/<tag>.json (a finished search is not repeated - you can stop and continue later)."""
    if optuna is None:
        raise ImportError('optuna is not installed:  pip install optuna')
    path = f'tuning/{tag}.json'
    fp = _fingerprint(tag, family, Xtr, ytr, multi)
    if os.path.exists(path) and not FORCE:
        saved = json.load(open(path))
        if saved.get('fingerprint') == fp:
            print(f'[{tag}] tuning result loaded from {path}  (CV objective {saved["best_value"]:.4f})')
            return saved['best_params']
    sp = space(family, multi)
    stage = None if multi else tag.split('_')[0]
    t0 = time.time()

    def objective(trial):
        p = _suggest(trial, sp)
        try:
            return pooled_r2(build(family, p, multi, stage), Xtr, ytr)
        except Exception:                                # an impossible combination -> skip this trial
            raise optuna.TrialPruned()

    def _cb(study, trial):
        if (trial.number + 1) % 10 == 0 or trial.number + 1 == N_TRIALS:
            print(f'   [{tag}] trial {trial.number + 1}/{N_TRIALS}   best CV objective = {study.best_value:.4f}   ({time.time() - t0:.0f} s)')
    sampler = optuna.samplers.TPESampler(seed=OPT_SEED, n_startup_trials=N_STARTUP, multivariate=True)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    print(f'[{tag}] Bayesian optimisation (Optuna TPE): {N_TRIALS} trials')
    study.optimize(objective, n_trials=N_TRIALS, callbacks=[_cb])
    best = dict(study.best_params)
    out = dict(tag=tag, family=family, best_params=best, best_value=float(study.best_value), n_trials=N_TRIALS,
               seconds=round(time.time() - t0, 1), fingerprint=fp)
    json.dump(out, open(path, 'w'), indent=1, default=str)
    try:
        study.trials_dataframe().to_csv(f'tuning/{tag}_trials.csv', index=False)
    except Exception:
        pass
    print(f'[{tag}] best CV objective = {study.best_value:.4f}   params = {best}')
    return best


# ============================================================== accuracy of one tuned model + the records used for selection
def evaluate(stage, family, params, Xtr, ytr, Xte, yte, multi=False, label=None):
    """fits the model on the train part and returns (fitted model, record with all accuracy measures)"""
    st = None if multi else stage
    est = build(family, params, multi, st).fit(Xtr, ytr)
    ptr, pte = np.asarray(est.predict(Xtr)), np.asarray(est.predict(Xte))
    ytr_v, yte_v = np.asarray(ytr, dtype=float), np.asarray(yte, dtype=float)
    rec = dict(stage=stage, family=family, params=params)
    rec['r2_train'] = float(r2_score(ytr_v, ptr))
    rec['r2_test'] = float(r2_score(yte_v, pte))
    rec.update(cv_metrics(build(family, params, multi, st), Xtr, ytr))
    try:                                                   # the classic measure of the original notebooks (reported only)
        rec['r2_cv5_classic'] = float(cross_val_score(build(family, params, multi, st), Xtr, ytr, cv=5).mean())
    except Exception:
        rec['r2_cv5_classic'] = float('nan')
    rec['r2_test_log'] = float(r2_score(np.log1p(np.clip(yte_v, 0, None)), np.log1p(np.clip(pte, 0, None))))
    rec['n_clipped_train_test'] = 0
    if isinstance(est, PosTarget) and not est.log:      # predictions that were below the lower limit before clipping
        rec['n_clipped_train_test'] = int((np.asarray(est.est_.predict(Xtr)) < est.lower_).sum() + (np.asarray(est.est_.predict(Xte)) < est.lower_).sum())
    rec['target_mode'] = TARGET_MODE if (st in LOG_STAGES) else 'plain'
    rec['mae_train'] = float(mean_absolute_error(ytr_v, ptr))
    rec['mae_test'] = float(mean_absolute_error(yte_v, pte))
    rec['gap_train_cv'] = rec['r2_train'] - rec['r2_cv']
    rec['gap_train_test'] = rec['r2_train'] - rec['r2_test']
    label = label or stage
    print(f'--- {family}  ({label})')
    print('train: R2 score for predicting', label, '= ', round(rec['r2_train'], 3))
    print('test : R2 score for predicting', label, '= ', round(rec['r2_test'], 3))
    print('CV   : R2 score for predicting', label, '= ', round(rec['r2_cv'], 3), '  (pooled out-of-fold, repeated 5-fold)')
    print('       classic cv5 (mean of 5 fold-R2, only for comparison) =', round(rec['r2_cv5_classic'], 3),
          '|  gap train-CV =', round(rec['gap_train_cv'], 3))
    return est, rec


def save_model(est, stage, family):
    joblib.dump(est, f'models/{stage}_{family}.sav')


def load_model(stage, family):
    return joblib.load(f'models/{stage}_{family}.sav')


def update_scores(stage, records):
    """records: {family: rec};  all stages are collected in scores_all.json"""
    allsc = json.load(open('scores_all.json')) if os.path.exists('scores_all.json') else {}
    allsc[stage] = records
    json.dump(allsc, open('scores_all.json', 'w'), indent=1, default=str)


def load_scores():
    return json.load(open('scores_all.json'))


def summary_table(records):
    cols = ['r2_train', 'r2_test', 'r2_cv', 'gap_train_cv', 'r2_cv5_classic', 'mae_train', 'mae_test', 'mae_cv']
    return pd.DataFrame({f: {c: r[c] for c in cols} for f, r in records.items()}).T.round(3)


# ============================================================== model selection
def select_main(records, gap_max=GAP_MAX):
    """MAIN RULE (validated without the test part):
       1) only models with  R2(train) - R2(CV) <= gap_max  are eligible  (limits over-fitting)
       2) among them the highest R2(CV) wins
       3) if no model is eligible the model with the smallest gap wins"""
    ok = {f: r for f, r in records.items() if r['gap_train_cv'] <= gap_max}
    if ok:
        return max(ok, key=lambda f: ok[f]['r2_cv'])
    return min(records, key=lambda f: records[f]['gap_train_cv'])


# alternative rules: ONLY FOR THE REPORT 'criteria_report' (they show in which direction the result moves if the rule is changed)
CRITERIA = {
    'MAIN: gap(train-CV)<=0.2, then max CV':      lambda R: select_main(R, 0.2),
    'gap(train-CV)<=0.1, then max CV':            lambda R: select_main(R, 0.1),
    'gap(train-CV)<=0.3, then max CV':            lambda R: select_main(R, 0.3),
    'max CV (no gap rule)':                       lambda R: max(R, key=lambda f: R[f]['r2_cv']),
    'min gap(train-CV)':                          lambda R: min(R, key=lambda f: R[f]['gap_train_cv']),
    'max classic cv5 (as in the old notebooks)':  lambda R: max(R, key=lambda f: R[f]['r2_cv5_classic']),
    'max CV on log scale':                        lambda R: max(R, key=lambda f: R[f]['r2_cv_log']),
    'min CV MAE':                                 lambda R: min(R, key=lambda f: R[f]['mae_cv']),
    'max min(test, CV)  [uses test]':             lambda R: max(R, key=lambda f: min(R[f]['r2_test'], R[f]['r2_cv'])),
    'min of max(gap train-test, gap train-CV) [uses test]': lambda R: min(R, key=lambda f: max(R[f]['gap_train_test'], R[f]['gap_train_cv'])),
    'max test  [NOT valid: selection on test]':   lambda R: max(R, key=lambda f: R[f]['r2_test']),
}


SELECTION_RULE = os.environ.get('BC_RULE', 'MAIN: gap(train-CV)<=0.2, then max CV')   # the rule used by the notebooks: any key of CRITERIA


def select_best(records):
    """the model chosen by the rule SELECTION_RULE (default: the main rule).  To use another rule from 'criteria_report' change
       SELECTION_RULE above (or set the environment variable BC_RULE) and re-run Step 1 (winner) and/or Step 3 (chains) - saved tuning results are re-used."""
    return CRITERIA[SELECTION_RULE](records)


def criteria_report(stages, path_csv='criteria_report.csv'):
    """for every criterion and every stage: which model is chosen and its train / test / CV R2.  stages = list of stage names found in scores_all.json"""
    S = load_scores()
    rows = []
    for crit, fn in CRITERIA.items():
        for st in stages:
            if st not in S:
                continue
            R = S[st]
            f = fn(R)
            r = R[f]
            rows.append(dict(criterion=crit, stage=st, chosen=f, r2_train=r['r2_train'], r2_test=r['r2_test'], r2_cv=r['r2_cv'],
                             r2_cv5_classic=r['r2_cv5_classic'], gap_train_cv=r['gap_train_cv'], mae_test=r['mae_test']))
    rep = pd.DataFrame(rows)
    old = pd.read_csv(path_csv) if os.path.exists(path_csv) else pd.DataFrame()
    if len(old):
        old = old[~old['stage'].isin(stages)]
        rep = pd.concat([old, rep], ignore_index=True)
    rep.to_csv(path_csv, index=False)
    return rep


# ============================================================== plots
def parity_plot(models, names, Xtr, ytr, Xte, yte, recs, suptitle, fname):
    """true-vs-predicted plots of the models (same layout as the original notebooks: scatter + box plots of the absolute errors + R2 text)"""
    n = len(models)
    fd1 = {'fontsize': 12, 'fontweight': 'bold', 'fontfamily': 'arial'}
    fd2 = {'fontsize': 24, 'fontweight': 'bold', 'color': 'k', 'fontfamily': 'arial'}
    fig = plt.figure(figsize=(10 * n, 10), dpi=150)
    gs = fig.add_gridspec(1, n, wspace=0.15)
    LIM = 1.1 * float(np.max(np.asarray(list(ytr) + list(yte), dtype=float)))
    rng = np.random.RandomState(0)
    ytr_v, yte_v = np.asarray(ytr, dtype=float), np.asarray(yte, dtype=float)
    for j, (m, nm) in enumerate(zip(models, names)):
        ax = fig.add_subplot(gs[0, j])
        ptr, pte = np.asarray(m.predict(Xtr)), np.asarray(m.predict(Xte))
        ax.scatter(ytr_v, ptr, s=180, color='navy', label='train', alpha=0.5)
        ax.scatter(yte_v, pte, s=140, color='r', label='test', alpha=0.6)
        ax.plot([0, LIM], [0, LIM], '-.', lw=1.2, label='yt=yp', alpha=.8, color='m')
        for box, err, col, lab, pos in ((0, np.abs(ytr_v - ptr).round(3), 'royalblue', 'Train', [0.08, .50, 0.22, 0.45]),
                                        (1, np.abs(yte_v - pte).round(3), 'coral', 'Test', [0.75, .05, 0.22, 0.45])):
            ax2 = ax.inset_axes(pos)
            ax2.set_xticks([]); ax2.tick_params(axis='y', labelsize=16)
            ax2.spines[['top', 'bottom', 'right', 'left']].set_color('gray')
            ax2.spines[['top', 'bottom', 'right', 'left']].set_linestyle('--')
            ax2.spines[['top', 'bottom', 'right', 'left']].set_alpha(0.5)
            ax2.set_facecolor('tan'); ax2.patch.set_alpha(0.2)
            ax2.boxplot(err, widths=0.85, tick_labels=[lab], meanline=True, vert=True, showfliers=False,
                        medianprops={"color": "b", "linewidth": 1.5}, boxprops={"color": "k", "linewidth": 1.5},
                        whiskerprops={"color": "k", "linewidth": 1.5}, capprops={"color": "k", "linewidth": 1.5})
            ax2.scatter(rng.normal(1, 0.1, len(err)), err, alpha=0.8, marker='o', s=80, color=col)
            top = 1.1 * max(err.max(), 1e-9)
            ax2.set_ylim([0, top]); ax2.text(0.6, top, 'Absolute Err', fontsize=19)
            ax2.tick_params(axis='y', which='both', direction='in', length=5, width=2)
        ax.set_xlim([-0.005 * LIM, LIM]); ax.set_ylim([-0.005 * LIM, LIM])
        ax.set_xlabel('True', fontdict=fd2)
        if j == 0:
            ax.set_ylabel('Prediction', fontdict=fd2)
        ax.set_title(nm, loc='center', fontdict=fd1, fontsize=24)
        ax.tick_params(labelcolor='k', labelsize='medium', width=3)
        ax.legend(loc='upper center', fontsize=20)
        ax.tick_params(axis='x', which='both', direction='in', length=5, width=2)
        ax.tick_params(axis='y', which='both', direction='in', length=5, width=2)
        r = recs[j]
        ax.text(0.33 * LIM, 0.125 * LIM, 'R2_train=' + str(round(r['r2_train'], 3)), fontsize=20)
        ax.text(0.33 * LIM, 0.083 * LIM, 'R2_test=' + str(round(r['r2_test'], 3)), fontsize=20)
        ax.text(0.33 * LIM, 0.042 * LIM, 'R2_CV=' + str(round(r['r2_cv'], 3)), fontsize=20)
    fig.suptitle(suptitle, fontsize=28, fontweight='bold', color='k', x=.18, y=0.96)
    plt.savefig(fname, dpi=150)
    plt.show()


def shap_plots(est, Xtr, tag):
    """SHAP plots (bar, beeswarm, violin): SAVED as PNG in ./shap/ (and shown); skipped with a message if shap is missing.  SHAP_SAVE"""
    try:
        import shap, os
        import matplotlib.pyplot as plt
        os.makedirs('shap', exist_ok=True)
        est = getattr(est, 'est_', est)                  # the tree model inside the wrapper (log variant: SHAP on the ln(1+y) scale)
        explainer = shap.Explainer(est, seed=30, algorithm='tree')
        sv = explainer(Xtr)
        imp = pd.DataFrame({'feature': list(Xtr.columns), 'mean_abs_shap': np.abs(sv.values).mean(axis=0)})
        imp['share_%'] = (100 * imp.mean_abs_shap / imp.mean_abs_shap.sum()).round(2)
        imp.sort_values('mean_abs_shap', ascending=False).to_csv(f'shap/{tag}_importance.csv', index=False)

        def save(name):
            plt.savefig(f'shap/{tag}_{name}.png', dpi=300, bbox_inches='tight'); plt.show(); plt.close('all')
        shap.plots.bar(sv, max_display=12, order=shap.Explanation.abs, show=False); plt.title(tag); save('bar')
        try:
            shap.plots.beeswarm(sv, max_display=12, log_scale=True, show=False)
        except Exception:
            shap.plots.beeswarm(sv, max_display=12, show=False)
        plt.title(tag); save('beeswarm')
        shap.summary_plot(sv, Xtr, plot_type="violin", color_bar_label='Feature value', layered_violin_max_num_bins=40, show=False)
        plt.title(tag); save('violin')
    except Exception as e:                           # never stop a long run because of a plot
        print(f'[SHAP skipped for {tag}] {type(e).__name__}: {e}')


# ============================================================== chains of models and curve reconstruction
CATS = [(-np.inf, 0.6, 'Low'), (0.6, 0.8, 'Medium'), (0.8, 0.9, 'High'), (0.9, np.inf, 'Very High')]    # accuracy classes of the paper


def run_chain(df, picks, tr, te, BC):
    """picks = {'T': family, 'K': family, 'b': family, 'a': family}.  K uses the PREDICTED T and a uses the PREDICTED b.
       Returns predictions, a table of parameter R2 and a table of curve accuracies."""
    M = {p: load_model(p, picks[p]) for p in 'TKba'}
    T_hat = M['T'].predict(df[F10]); b_hat = M['b'].predict(df[F10])
    XK = df[FK].copy(); XK['T'] = T_hat; K_hat = M['K'].predict(XK)
    Xa = df[FA].copy(); Xa['b'] = b_hat; a_hat = M['a'].predict(Xa)
    pr = {'T': T_hat, 'K': K_hat, 'b': b_hat, 'a': a_hat}
    par, cur = [], []
    te_set = set(te)
    for p in 'TKba':
        y = df[p].values
        par.append(dict(parameter=p, model=picks[p], R2_train=r2_score(y[tr], pr[p][tr]), R2_test=r2_score(y[te], pr[p][te]),
                        MAE_test=float(np.abs(y[te] - pr[p][te]).mean())))
    for p, par_in in (('K', 'T'), ('a', 'b')):             # the same model but with the TRUE T / b as input
        o = M[p].predict(df[FK] if p == 'K' else df[FA]); y = df[p].values
        par.append(dict(parameter=f'{p} (true {par_in} as input)', model=picks[p], R2_train=r2_score(y[tr], o[tr]),
                        R2_test=r2_score(y[te], o[te]), MAE_test=float(np.abs(y[te] - o[te]).mean())))
    for i in range(len(df)):
        t_, c_ = BC[i]
        Gt = Gompertz(t_, df['K'].iloc[i], df['T'].iloc[i]); Gp = Gompertz(t_, max(K_hat[i], 1e-6), T_hat[i])
        Dt = dose_response(t_, df['a'].iloc[i], df['b'].iloc[i]); Dp = dose_response(t_, max(a_hat[i], 1e-6), max(b_hat[i], 1e-6))
        cur.append(dict(row=i, split='test' if i in te_set else 'train',
                        R2_Gompertz_pred_vs_true=r2_score(Gt, Gp), R2_DoseResponse_pred_vs_true=r2_score(Dt, Dp),
                        R2_Gompertz_pred_vs_measured=r2_score(c_, Gp), R2_DoseResponse_pred_vs_measured=r2_score(c_, Dp)))
    return pr, pd.DataFrame(par), pd.DataFrame(cur)


def class_share(cur, col):
    t = cur[cur.split == 'test']
    return {n: round(100 * float(((t[col] >= lo) & (t[col] < hi)).mean()), 1) for lo, hi, n in CATS}
