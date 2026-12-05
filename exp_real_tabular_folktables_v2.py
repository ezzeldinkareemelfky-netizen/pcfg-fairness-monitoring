"""
Folktables ACSIncome v2 (CPU, ~2 min):
- Fixes tau_global calibration objective with min(DIR, 1.0) to prevent over-selection.
- Reports per-sex selection rates (Male A=0 vs Female A=1) and signed TPR/FPR gaps.
- Adds HistGradientBoostingClassifier (GBM) imputer + ROC-AUC alongside LogisticRegression.
- Computes Nadeau-Bengio corrected t-tests and TOST equivalence tests.
Usage:
  pip install folktables fairlearn scikit-learn numpy pandas scipy
  python exp_real_tabular_folktables_v2.py --state CA --year 2018 --n_seeds 10
"""
import argparse, json, math
import numpy as np
from scipy import stats
from folktables import ACSDataSource, ACSIncome
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import ExponentiatedGradient, EqualizedOdds
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def eval_metrics(y_true, y_pred, a_attr):
    acc = float((y_true == y_pred).mean())
    sel = float(y_pred.mean())
    tp = float(((y_true == 1) & (y_pred == 1)).sum())
    prec = float(tp / max((y_pred == 1).sum(), 1.0))
    p1 = float(y_pred[a_attr == 1].mean())  # Female (SEX==2)
    p0 = float(y_pred[a_attr == 0].mean())  # Male (SEX==1)
    dir_val = float(p1 / max(p0, 1e-9))
    tpr1 = float(y_pred[(a_attr == 1) & (y_true == 1)].mean())
    tpr0 = float(y_pred[(a_attr == 0) & (y_true == 1)].mean())
    fpr1 = float(y_pred[(a_attr == 1) & (y_true == 0)].mean())
    fpr0 = float(y_pred[(a_attr == 0) & (y_true == 0)].mean())
    return {
        "accuracy": acc, "sel_rate": sel, "sel_male": p0, "sel_female": p1,
        "precision": prec, "dir": dir_val,
        "tpr_gap_signed": tpr1 - tpr0, "fpr_gap_signed": fpr1 - fpr0,
        "tpr_gap": abs(tpr1 - tpr0), "fpr_gap": abs(fpr1 - fpr0),
    }


def fit_adv_mlp(X, y, a, seed=42, sample_weight=None, hidden=32, lr=0.08, n_iter=600, lam1=2.5, lam2=1.5):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W1 = rng.normal(0, 0.2, size=(d, hidden)); b1 = np.zeros(hidden)
    Wt = rng.normal(0, 0.2, size=(hidden, 1)); bt = np.zeros(1)
    Wa = rng.normal(0, 0.2, size=(hidden, 1)); ba = np.zeros(1)
    sw = np.ones((n, 1)) if sample_weight is None else (sample_weight / sample_weight.mean()).reshape(-1, 1)
    yc, ac = y.reshape(-1, 1), a.reshape(-1, 1)
    m11, m01 = (ac == 1) & (yc == 1), (ac == 0) & (yc == 1)
    m10, m00 = (ac == 1) & (yc == 0), (ac == 0) & (yc == 0)
    for _ in range(n_iter):
        z1 = X @ W1 + b1
        h = np.maximum(0.0, z1)
        py = 1.0 / (1.0 + np.exp(-np.clip(h @ Wt + bt, -25, 25)))
        pa = 1.0 / (1.0 + np.exp(-np.clip(h @ Wa + ba, -25, 25)))
        dpy = sw * (py - yc) / n
        if m11.sum() > 0 and m01.sum() > 0:
            gt = py[m11].mean() - py[m01].mean()
            dpy[m11] += 2 * lam1 * gt / m11.sum()
            dpy[m01] -= 2 * lam1 * gt / m01.sum()
        if m10.sum() > 0 and m00.sum() > 0:
            gf = py[m10].mean() - py[m00].mean()
            dpy[m10] += 2 * lam1 * gf / m10.sum()
            dpy[m00] -= 2 * lam1 * gf / m00.sum()
        dpa = (pa - ac) / n
        dh = dpy @ Wt.T - lam2 * (dpa @ Wa.T)
        dz1 = dh * (z1 > 0)
        Wt -= lr * (h.T @ dpy); bt -= lr * dpy.sum(axis=0)
        Wa -= lr * (h.T @ dpa); ba -= lr * dpa.sum(axis=0)
        W1 -= lr * (X.T @ dz1); b1 -= lr * dz1.sum(axis=0)
    return (W1, b1, Wt, bt)


def pred_mlp(X, mlp):
    W1, b1, Wt, bt = mlp
    h = np.maximum(0.0, X @ W1 + b1)
    return (1.0 / (1.0 + np.exp(-np.clip(h @ Wt + bt, -25, 25)))).ravel()


def nb_tost(a, b, delta=0.02, k=10, tr=0.70, te=0.30):
    diffs = np.array(a) - np.array(b)
    se = math.sqrt((1.0 / k + te / tr) * np.var(diffs, ddof=1))
    t_lo = (np.mean(diffs) + delta) / max(se, 1e-12)
    t_hi = (delta - np.mean(diffs)) / max(se, 1e-12)
    p_tost = max(1 - stats.t.cdf(t_lo, df=k-1), 1 - stats.t.cdf(t_hi, df=k-1))
    return float(np.mean(diffs)), float(p_tost)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="CA")
    ap.add_argument("--year", default="2018")
    ap.add_argument("--max_rows", type=int, default=20000)
    ap.add_argument("--n_seeds", type=int, default=10)
    args, _ = ap.parse_known_args()

    ds = ACSDataSource(survey_year=args.year, horizon="1-Year", survey="person")
    acs = ds.get_data(states=[args.state], download=True)
    feat, label, _ = ACSIncome.df_to_pandas(acs)
    if len(feat) > args.max_rows:
        idx = np.random.default_rng(42).choice(len(feat), size=args.max_rows, replace=False)
        feat, label = feat.iloc[idx].reset_index(drop=True), label.iloc[idx].reset_index(drop=True)
    a = (feat["SEX"].to_numpy() == 2).astype(int)
    X = feat.drop(columns=["SEX"]).to_numpy(dtype=float)
    y = label.to_numpy(dtype=int).ravel()

    methods = ["ERM", "ExpGrad", "Hardt_Oracle", "Hardt_Imputed_LR", "Hardt_Imputed_GBM", "Eq8_tau050", "PCFG_CappedDIR"]
    agg = {m: [] for m in methods}
    aucs_lr, aucs_gbm = [], []

    for s in range(42, 42 + args.n_seeds):
        X_tr, X_te, y_tr, y_te, a_tr, a_te = train_test_split(X, y, a, test_size=0.30, random_state=s, stratify=y)
        sc = StandardScaler().fit(X_tr)
        X_trs, X_tes = sc.transform(X_tr), sc.transform(X_te)

        clf = LogisticRegression(max_iter=500).fit(X_trs, y_tr)
        agg["ERM"].append(eval_metrics(y_te, clf.predict(X_tes), a_te))

        eg = ExponentiatedGradient(LogisticRegression(max_iter=500), constraints=EqualizedOdds())
        eg.fit(X_trs, y_tr, sensitive_features=a_tr)
        agg["ExpGrad"].append(eval_metrics(y_te, eg.predict(X_tes), a_te))

        to = ThresholdOptimizer(estimator=clf, constraints="equalized_odds", prefit=True)
        to.fit(X_trs, y_tr, sensitive_features=a_tr)
        agg["Hardt_Oracle"].append(eval_metrics(y_te, to.predict(X_tes, sensitive_features=a_te), a_te))

        imp_lr = LogisticRegression(max_iter=500).fit(X_trs, a_tr)
        aucs_lr.append(roc_auc_score(a_te, imp_lr.predict_proba(X_tes)[:, 1]))
        agg["Hardt_Imputed_LR"].append(eval_metrics(y_te, to.predict(X_tes, sensitive_features=imp_lr.predict(X_tes)), a_te))

        imp_gbm = HistGradientBoostingClassifier(random_state=s).fit(X_trs, a_tr)
        aucs_gbm.append(roc_auc_score(a_te, imp_gbm.predict_proba(X_tes)[:, 1]))
        agg["Hardt_Imputed_GBM"].append(eval_metrics(y_te, to.predict(X_tes, sensitive_features=imp_gbm.predict(X_tes)), a_te))

        w = np.ones(len(y_tr))
        for av in [0, 1]:
            for yv in [0, 1]:
                m = (a_tr == av) & (y_tr == yv)
                w[m] = ((a_tr == av).mean() * (y_tr == yv).mean()) / max(m.mean(), 1e-6)
        mlp = fit_adv_mlp(X_trs, y_tr, a_tr, seed=s, sample_weight=w)
        p_tr, p_te = pred_mlp(X_trs, mlp), pred_mlp(X_tes, mlp)
        agg["Eq8_tau050"].append(eval_metrics(y_te, (p_te >= 0.50).astype(int), a_te))

        # Capped DIR objective: min(DIR, 1.0) so over-selection above 1.0 is not rewarded
        best_tau, best_obj = 0.50, -1e9
        for tau in np.linspace(0.20, 0.55, 36):
            mtr = eval_metrics(y_tr, (p_tr >= tau).astype(int), a_tr)
            obj = (1.0 if mtr["dir"] >= 0.80 else 0.0) + min(mtr["dir"], 1.0) + 0.4 * mtr["accuracy"] - max(mtr["tpr_gap"], mtr["fpr_gap"])
            if obj > best_obj:
                best_obj, best_tau = obj, float(tau)
        agg["PCFG_CappedDIR"].append(eval_metrics(y_te, (p_te >= best_tau).astype(int), a_te))

    out = {
        "imputer_auc_lr": float(np.mean(aucs_lr)),
        "imputer_auc_gbm": float(np.mean(aucs_gbm)),
        "methods": {
            m: {k: {"mean": float(np.mean([r[k] for r in rows])), "sd": float(np.std([r[k] for r in rows], ddof=1))} for k in rows[0]}
            for m, rows in agg.items()
        },
        "tost_pcfg_vs_erm_acc_delta002": nb_tost([r["accuracy"] for r in agg["PCFG_CappedDIR"]], [r["accuracy"] for r in agg["ERM"]], delta=0.02),
    }
    with open("real_folktables_v2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved real_folktables_v2_results.json")


if __name__ == "__main__":
    main()