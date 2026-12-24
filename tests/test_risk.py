import pandas as pd

from src.data_loader import generate_sample_credit_data, load_csv
from src.metrics import compute_portfolio_summary, default_rate_by_group
from src.model import train_baseline_logistic


def test_portfolio_summary_and_denominators():
    df = pd.DataFrame(
        {
            "group": ["A", "A", "B", "B", "B"],
            "default_label": [1, 0, 1, 1, None],  # 4 eligible, 3 defaults => 75.0%
        }
    )
    summary = compute_portfolio_summary(df)
    assert summary["eligible_records"] == 4
    assert summary["unknown_labels"] == 1
    assert summary["default_count"] == 3
    assert summary["default_rate_pct"] == 75.0

    grp = default_rate_by_group(df, "group")
    b_row = grp[grp["group"] == "B"].iloc[0]
    assert b_row["eligible_n"] == 2
    assert b_row["default_rate_pct"] == 100.0


def test_leakage_safe_logistic_pipeline(tmp_path):
    csv_path = generate_sample_credit_data(tmp_path / "credit.csv", n_rows=120, seed=42)
    df = load_csv(csv_path)

    res = train_baseline_logistic(
        df,
        numeric_features=["loan_amount_inr", "dti_ratio_pct", "credit_score"],
        categorical_features=["employment_category"],
        test_size=0.25,
        threshold=0.5,
        random_state=42,
    )
    assert "roc_auc" in res
    assert 0.0 <= res["roc_auc"] <= 1.0
    assert 0.0 <= res["pr_auc"] <= 1.0