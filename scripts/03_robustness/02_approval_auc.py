"""승인 예측 AUC가 어느 변수에서 나오는지 확인한다."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output"
(OUT / "tables").mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N_TREE = 2_000_000
FIN_VARS = ["amount", "credit_score_proxy", "dti", "emp_length_years"]


def auc_for(X, y, label):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=10, n_jobs=-1, random_state=RANDOM_STATE
    )
    clf.fit(X_tr, y_tr)
    pred = clf.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, pred)
    print(f"  [{label}] AUC={auc:.4f} (features={list(X.columns)})")
    return auc


def main():

    feature_list = pd.DataFrame(
        {
            "feature": FIN_VARS + ["pct_nonwhite"],
            "used_in": "stage1 RandomForest (financial_only / financial_plus_race)",
        }
    )
    feature_list.to_csv(OUT / "tables" / "rq1_feature_list.csv", index=False)
    print("\n[feature list used in RQ1 RF model]")
    print(feature_list.to_string(index=False))

    import pyarrow.parquet as pq

    pq.ParquetFile(PROCESSED_DIR / "approval_combined.parquet").schema.names

    # load data, reproduce the tree subsample
    combined = pd.read_parquet(
        PROCESSED_DIR / "approval_combined.parquet",
        columns=["approved"] + FIN_VARS + ["pct_nonwhite"],
    ).dropna(subset=FIN_VARS + ["pct_nonwhite"])
    tree_df = combined.sample(n=min(SUBSAMPLE_N_TREE, len(combined)), random_state=RANDOM_STATE)
    y = tree_df["approved"].astype(int)
    print(
        f"\n[subsample] n={len(tree_df):,} (matches RQ1's tree sample), "
        f"approved rate={y.mean():.1%}"
    )

    # single-feature AUCs: which variable alone drives separation?
    rows = []
    for feat in FIN_VARS:
        auc = auc_for(tree_df[[feat]], y, f"single-feature: {feat}")
        rows.append({"feature": feat, "auc_alone": auc})
    single_auc = pd.DataFrame(rows).sort_values("auc_alone", ascending=False)
    single_auc.to_csv(OUT / "tables" / "rq1_single_feature_auc.csv", index=False)

    # full model AUC, and AUC excluding credit_score_proxy
    auc_full = auc_for(tree_df[FIN_VARS], y, "all financial vars")
    auc_excl = auc_for(
        tree_df[[c for c in FIN_VARS if c != "credit_score_proxy"]],
        y,
        "all financial vars EXCLUDING credit_score_proxy",
    )

    excl_df = pd.DataFrame(
        [
            {"model": "financial_only (all 4 vars)", "auc": auc_full},
            {"model": "financial_only, excl. credit_score_proxy", "auc": auc_excl},
            {
                "model": "credit_score_proxy alone",
                "auc": single_auc.loc[
                    single_auc["feature"] == "credit_score_proxy", "auc_alone"
                ].iloc[0],
            },
        ]
    )
    excl_df.to_csv(OUT / "tables" / "rq1_auc_excl_credit_score.csv", index=False)

    print("\n--- single-feature AUC ranking ---")
    print(single_auc.to_string(index=False))
    print("\n--- exclusion comparison ---")
    print(excl_df.to_string(index=False))


if __name__ == "__main__":
    main()
