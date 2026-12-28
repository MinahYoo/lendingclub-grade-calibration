"""재직 연수를 넣거나 뺐을 때 H1 계수와 AUC의 변화."""

from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output"
(OUT / "tables").mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N_LOGIT = 800_000
SUBSAMPLE_N_TREE = 2_000_000
SEEDS = [42, 1, 7, 123, 2024]

FIN_VARS_ORIG = ["amount", "credit_score_proxy", "dti", "emp_length_years"]
FIN_VARS_CORRECTED = ["amount", "credit_score_proxy", "dti"]
RACE_SIMPLE = ["pct_nonwhite"]
RACE_DETAIL = ["pct_black", "pct_asian", "pct_native", "pct_hispanic"]


def load_h1_sample():
    df = pd.read_parquet(PROCESSED_DIR / "approval_combined.parquet")
    required = FIN_VARS_ORIG + RACE_DETAIL + ["pct_nonwhite", "state", "app_year"]
    df = df.dropna(subset=required)
    return df


def diagnose_contamination(df):
    """Share of zero employment length by approval status."""
    grp = df.groupby("approved")["emp_length_years"].describe()
    print("\n--- emp_length_years by approved/rejected ---")
    print(grp)
    zero_share = df.groupby("approved")["emp_length_years"].apply(lambda s: (s == 0).mean())
    print("\nshare with emp_length_years == 0:")
    print(zero_share)
    out = grp.reset_index()
    out["share_zero"] = out["approved"].map(zero_share)
    out.to_csv(OUT / "tables" / "emp_length_contamination_diagnosis.csv", index=False)
    return out


def build_design(df, fin_vars, race_vars):
    X = df[fin_vars + race_vars].copy()
    year_dummies = pd.get_dummies(df["app_year"].astype(int), prefix="year", drop_first=True)
    state_dummies = pd.get_dummies(df["state"], prefix="state", drop_first=True)
    X = pd.concat([X, year_dummies, state_dummies], axis=1)
    return sm.add_constant(X, has_constant="add").astype(float)


def fit_logit(df, fin_vars, race_vars, label):
    X = build_design(df, fin_vars, race_vars)
    y = df["approved"].astype(float)
    result = sm.GLM(y, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["state"].values}
    )
    out = pd.DataFrame(
        {"coef": result.params, "std_err": result.bse, "p_value": result.pvalues}
    ).loc[fin_vars + race_vars + ["const"]]
    print(f"\n--- {label} ---")
    print(out.to_string())
    return out


def main():
    df = load_h1_sample()
    print(f"[sample] H1 dropna'd population n={len(df):,}")

    diagnose_contamination(df)

    logit_df = df.sample(n=min(SUBSAMPLE_N_LOGIT, len(df)), random_state=RANDOM_STATE)
    rows = []
    for spec_name, fin_vars in [
        ("original (incl. emp_length_years)", FIN_VARS_ORIG),
        ("corrected (excl. emp_length_years)", FIN_VARS_CORRECTED),
    ]:
        for race_label, race_vars in [("RACE_SIMPLE", RACE_SIMPLE), ("RACE_DETAIL", RACE_DETAIL)]:
            out = fit_logit(logit_df, fin_vars, race_vars, f"{spec_name}, {race_label}")
            for var in race_vars:
                rows.append(
                    {
                        "spec": spec_name,
                        "race_spec": race_label,
                        "variable": var,
                        "coef": out.loc[var, "coef"],
                        "se": out.loc[var, "std_err"],
                        "p_value": out.loc[var, "p_value"],
                        "n": len(logit_df),
                    }
                )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(OUT / "tables" / "h1_with_vs_without_emplen.csv", index=False)

    # multi-seed robustness for the corrected (RACE_SIMPLE) spec
    print("\n--- multi-seed robustness, corrected spec, RACE_SIMPLE ---")
    seed_rows = []
    for seed in SEEDS:
        d = df.sample(n=min(SUBSAMPLE_N_LOGIT, len(df)), random_state=seed)
        out = fit_logit(d, FIN_VARS_CORRECTED, RACE_SIMPLE, f"corrected, seed={seed}")
        seed_rows.append(
            {
                "seed": seed,
                "n": len(d),
                "coef_pct_nonwhite": out.loc["pct_nonwhite", "coef"],
                "se": out.loc["pct_nonwhite", "std_err"],
                "p_value": out.loc["pct_nonwhite", "p_value"],
            }
        )
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(OUT / "tables" / "h1_without_emplen_multiseed.csv", index=False)
    print("\n[multi-seed summary]")
    print(seed_df.to_string(index=False))
    n_sig_negative = ((seed_df["coef_pct_nonwhite"] < 0) & (seed_df["p_value"] < 0.05)).sum()
    print(
        f"\n[robustness] {n_sig_negative}/{len(SEEDS)} seeds give a significant NEGATIVE "
        f"pct_nonwhite coefficient once emp_length_years is dropped"
    )

    # tree AUC comparison, with vs without emp_length_years
    print("\n--- RandomForest AUC, financial_only, with vs without emp_length_years ---")
    tree_df = df.sample(n=min(SUBSAMPLE_N_TREE, len(df)), random_state=RANDOM_STATE)
    auc_rows = []
    for spec_name, fin_vars in [
        ("original (incl. emp_length_years)", FIN_VARS_ORIG),
        ("corrected (excl. emp_length_years)", FIN_VARS_CORRECTED),
    ]:
        X = tree_df[fin_vars].copy()
        y = tree_df["approved"].astype(int)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, n_jobs=-1, random_state=RANDOM_STATE
        )
        clf.fit(X_tr, y_tr)
        auc = roc_auc_score(y_te, clf.predict_proba(X_te)[:, 1])
        print(f"  [{spec_name}] AUC={auc:.4f}")
        auc_rows.append({"spec": spec_name, "auc": auc, "n_train": len(X_tr), "n_test": len(X_te)})
    pd.DataFrame(auc_rows).to_csv(
        OUT / "tables" / "h1_tree_auc_with_vs_without_emplen.csv", index=False
    )


if __name__ == "__main__":
    main()
