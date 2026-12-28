"""부도와 상환 완료의 원인별 위험모형 (논문 표 7)."""

from pathlib import Path

import pandas as pd
from lifelines import CoxPHFitter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "output"
(OUT / "tables").mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
SUBSAMPLE_N = 500_000
COX_VARS = ["pct_nonwhite", "fico_avg", "dti", "emp_length_years", "annual_inc", "revol_util"]


def load_pool():
    df = pd.read_parquet(PROCESSED_DIR / "accepted_survival.parquet")
    n_pool = len(df)
    print(f"[load] accepted_survival.parquet: n_pool={n_pool:,}")
    df["event_default"] = (df["loan_status"] == "Charged Off").astype(int)
    df["event_payoff"] = (df["loan_status"] == "Fully Paid").astype(int)
    assert (df["event_default"] + df["event_payoff"] <= 1).all()
    return df, n_pool


def fit_cause_specific(df, event_col, label):
    cox_df = df[["duration_months", event_col, "sub_grade"] + COX_VARS].copy()
    cph = CoxPHFitter(penalizer=0.001)
    cph.fit(
        cox_df,
        duration_col="duration_months",
        event_col=event_col,
        strata=["sub_grade"],
        robust=True,
    )
    n_events = int(df[event_col].sum())
    print(f"\n--- Model [{label}]: event_col={event_col} (n_events={n_events:,}) ---")
    print(cph.summary[["coef", "exp(coef)", "se(coef)", "p"]])
    out = cph.summary[["coef", "exp(coef)", "se(coef)", "p"]].reset_index()
    out.columns = ["variable", "coef_log_hazard", "hazard_ratio", "se", "p_value"]
    out.insert(0, "n_events", n_events)
    out.insert(0, "model", label)
    return out


def main():
    df, n_pool = load_pool()

    df_fit = df.sample(n=min(SUBSAMPLE_N, len(df)), random_state=RANDOM_STATE)
    n_fit = len(df_fit)
    print(
        f"  event_default={df_fit['event_default'].sum():,}  "
        f"event_payoff={df_fit['event_payoff'].sum():,}  "
        f"still-censored (Current/Late/Grace)={n_fit - df_fit['event_default'].sum() - df_fit['event_payoff'].sum():,}"
    )

    model_a = fit_cause_specific(df_fit, "event_default", "A: cause-specific, default=event")
    model_b = fit_cause_specific(df_fit, "event_payoff", "B: cause-specific, payoff=event")

    combined = pd.concat([model_a, model_b], ignore_index=True)
    combined.insert(0, "n_pool", n_pool)
    combined.insert(1, "n_fit", n_fit)
    combined.to_csv(OUT / "tables" / "competing_risks_cause_specific.csv", index=False)


if __name__ == "__main__":
    main()
