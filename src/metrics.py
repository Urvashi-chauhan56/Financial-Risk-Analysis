import pandas as pd
from scipy import stats


def build_data_profile(df: pd.DataFrame) -> pd.DataFrame:
    n_rows = max(len(df), 1)
    rows = []
    for col in df.columns:
        miss = int(df[col].isna().sum())
        rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": miss,
                "missing_pct": round(miss / n_rows * 100, 2),
                "unique_values": int(df[col].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def compute_portfolio_summary(df: pd.DataFrame, target_col: str = "default_label") -> dict:
    """Calculate portfolio default metrics with explicit eligible denominators."""
    if target_col not in df.columns:
        return {"error": f"Target column '{target_col}' not found."}

    eligible = df[df[target_col].isin([0, 1])].copy()
    unknown_count = int(len(df) - len(eligible))
    n_eligible = int(len(eligible))

    if n_eligible == 0:
        return {
            "total_records": int(len(df)),
            "eligible_records": 0,
            "unknown_labels": unknown_count,
            "default_count": 0,
            "non_default_count": 0,
            "default_rate_pct": None,
        }

    defaults = int((eligible[target_col] == 1).sum())
    non_defaults = int((eligible[target_col] == 0).sum())
    rate_pct = round(defaults / n_eligible * 100, 2)

    return {
        "total_records": int(len(df)),
        "eligible_records": n_eligible,
        "unknown_labels": unknown_count,
        "default_count": defaults,
        "non_default_count": non_defaults,
        "default_rate_pct": rate_pct,
    }


def default_rate_by_group(
    df: pd.DataFrame, group_col: str, target_col: str = "default_label", min_display: int = 10
) -> pd.DataFrame:
    """Calculate group-level default rates with denominators and zero-denominator protection."""
    eligible = df[df[target_col].isin([0, 1])].copy()
    if eligible.empty or group_col not in eligible.columns:
        return pd.DataFrame()

    grp = eligible.groupby(group_col, dropna=False)[target_col].agg(
        eligible_n="count",
        default_count="sum",
    ).reset_index()
    grp[group_col] = grp[group_col].fillna("Missing").astype(str)
    grp["default_rate_pct"] = (grp["default_count"] / grp["eligible_n"].replace(0, pd.NA) * 100).round(2)
    grp["small_sample_flag"] = grp["eligible_n"] < min_display
    return grp.sort_values("default_rate_pct", ascending=False).reset_index(drop=True)


def run_chi_square_association(
    df: pd.DataFrame, group_col: str, target_col: str = "default_label"
) -> dict:
    eligible = df[df[target_col].isin([0, 1])][[group_col, target_col]].dropna()
    if eligible.empty:
        return {"error": "No eligible observations for Chi-square test."}

    ct = pd.crosstab(eligible[group_col].astype(str), eligible[target_col].astype(int))
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return {"error": "Need at least 2 groups and both outcome classes (0 and 1)."}

    chi2, p_val, dof, expected = stats.chi2_contingency(ct)
    min_exp = float(expected.min())
    return {
        "test": "Chi-Square Test of Independence",
        "variables": f"{group_col} vs {target_col}",
        "n": int(len(eligible)),
        "statistic": round(float(chi2), 4),
        "p_value": float(f"{p_val:.6g}"),
        "dof": int(dof),
        "min_expected_cell": round(min_exp, 2),
        "warning": "Some expected cells < 5; interpret cautiously." if min_exp < 5 else "Assumptions satisfied.",
    }