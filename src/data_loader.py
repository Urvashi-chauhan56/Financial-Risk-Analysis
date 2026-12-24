from pathlib import Path
import numpy as np
import pandas as pd

from src.config import SAMPLE_CREDIT_PATH


def generate_sample_credit_data(
    output_path: Path | str = SAMPLE_CREDIT_PATH, n_rows: int = 360, seed: int = 42
) -> Path:
    """Generate a synthetic, de-identified credit-risk dataset for educational EDA only."""
    rng = np.random.default_rng(seed)

    purposes = ["Home Improvement", "Debt Consolidation", "Education", "Small Business", "Auto"]
    employment = ["Salaried", "Self-Employed", "Contract", "Unemployed/Other"]
    income_bands = ["Low (<4L)", "Middle (4L-10L)", "Upper-Mid (10L-20L)", "High (>20L)"]

    rows = []
    for i in range(1, n_rows + 1):
        purpose = str(rng.choice(purposes, p=[0.20, 0.30, 0.18, 0.17, 0.15]))
        emp = str(rng.choice(employment, p=[0.55, 0.25, 0.15, 0.05]))
        inc_band = str(rng.choice(income_bands, p=[0.22, 0.40, 0.25, 0.13]))

        loan_amount = float(np.round(rng.uniform(50000, 1200000), -3))
        term_months = int(rng.choice([12, 24, 36, 48, 60], p=[0.12, 0.23, 0.32, 0.18, 0.15]))
        dti_ratio = float(np.round(np.clip(rng.normal(28, 11), 5, 75), 1))
        interest_rate = float(np.round(np.clip(rng.normal(11.5 + (0.12 * dti_ratio), 2.5), 6.5, 24.0), 2))
        credit_score = int(np.clip(rng.normal(690 - (2.1 * dti_ratio), 55), 350, 850))

        # Log-odds risk simulation for realistic class imbalance (~18-24% default)
        logit = (
            -2.2
            + 0.045 * (dti_ratio - 25)
            - 0.008 * (credit_score - 650)
            + 0.08 * (interest_rate - 12)
            + (0.55 if emp == "Unemployed/Other" else 0.0)
            + (0.35 if purpose == "Small Business" else 0.0)
        )
        prob_default = 1.0 / (1.0 + np.exp(-logit))
        default_label = int(rng.random() < prob_default)

        # Inject a small amount of missing values for data-quality demonstrations
        if rng.random() < 0.04:
            dti_ratio = np.nan
        if rng.random() < 0.03:
            interest_rate = np.nan

        rows.append(
            {
                "record_id": f"LN-{i:04d}",
                "loan_amount_inr": loan_amount,
                "term_months": term_months,
                "interest_rate_pct": interest_rate,
                "dti_ratio_pct": dti_ratio,
                "credit_score": credit_score,
                "income_band": inc_band,
                "employment_category": emp,
                "loan_purpose": purpose,
                "default_label": default_label,
            }
        )

    df = pd.DataFrame(rows)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_csv(source) -> pd.DataFrame:
    df = pd.read_csv(source)
    df.columns = [str(c).strip() for c in df.columns]
    return df