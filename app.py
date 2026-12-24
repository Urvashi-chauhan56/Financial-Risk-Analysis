import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import DEFAULT_SEED, ID_COL, MIN_SUBGROUP_DISPLAY, SAMPLE_CREDIT_PATH, TARGET_COL
from src.data_loader import generate_sample_credit_data, load_csv
from src.exporter import df_to_csv_bytes
from src.metrics import (
    build_data_profile,
    compute_portfolio_summary,
    default_rate_by_group,
    run_chi_square_association,
)
from src.model import train_baseline_logistic

st.set_page_config(
    page_title="Financial Risk Analysis | Credit Risk EDA",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Executive Fintech Theme: Deep Charcoal Navy + Gold/Amber & Slate Teal
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 85% 12%, rgba(217, 119, 6, 0.14), transparent 36%),
                    radial-gradient(circle at 12% 85%, rgba(2, 132, 199, 0.10), transparent 34%),
                    linear-gradient(145deg, #070C15 0%, #0E1726 52%, #09101C 100%);
        color: #F8FAFC;
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #060A12 0%, #0C1524 100%);
        border-right: 1px solid rgba(217, 119, 6, 0.22);
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }

    /* Sleek Sidebar Header & Pill Navigation */
    .sidebar-brand {
        background: linear-gradient(135deg, rgba(217, 119, 6, 0.14), rgba(2, 132, 199, 0.12));
        border: 1px solid rgba(217, 119, 6, 0.35);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin-bottom: 1.2rem;
    }
    .sidebar-brand-title {
        font-size: 1.35rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FCD34D 0%, #38BDF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .sidebar-pill {
        display: inline-block;
        margin-top: 0.4rem;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: #FCD34D !important;
        background: rgba(217, 119, 6, 0.16);
        border: 1px solid rgba(217, 119, 6, 0.4);
    }
    .nav-label {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        color: #94A3B8 !important;
        margin: 0.6rem 0 0.5rem 0.2rem;
        text-transform: uppercase;
    }
    section[data-testid="stSidebar"] .stButton > button {
        width: 100%;
        text-align: left !important;
        justify-content: flex-start !important;
        background: rgba(15, 23, 42, 0.75) !important;
        color: #E2E8F0 !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        border-radius: 12px !important;
        padding: 0.68rem 1rem !important;
        font-weight: 600 !important;
        margin-bottom: 0.35rem !important;
        transition: all 0.2s ease !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        border-color: rgba(217, 119, 6, 0.65) !important;
        background: rgba(30, 41, 59, 0.9) !important;
    }
    section[data-testid="stSidebar"] button[kind="primary"] {
        background: linear-gradient(90deg, rgba(217, 119, 6, 0.28) 0%, rgba(180, 83, 9, 0.18) 100%) !important;
        border: 1px solid #F59E0B !important;
        color: #FEF3C7 !important;
        box-shadow: 0 0 18px rgba(245, 158, 11, 0.28) !important;
    }

    .hero-card {
        background: linear-gradient(125deg, rgba(15, 23, 42, 0.92) 0%, rgba(30, 41, 59, 0.78) 100%);
        border: 1px solid rgba(217, 119, 6, 0.38);
        border-left: 5px solid #D97706;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.32);
    }
    .badge {
        display: inline-block;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        background: rgba(217, 119, 6, 0.18);
        color: #FCD34D;
        border: 1px solid rgba(217, 119, 6, 0.45);
        margin-bottom: 0.55rem;
    }
    .stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(90deg, #D97706 0%, #B45309 100%) !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 9px !important;
    }
    div[data-testid="stMetric"] {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-top: 3px solid #D97706;
        border-radius: 12px;
        padding: 1rem 1.2rem;
    }
    div[data-testid="stMetricLabel"] { color: #94A3B8 !important; font-weight: 600 !important; }
    div[data-testid="stMetricValue"] { color: #F8FAFC !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

plt.rcParams.update(
    {
        "figure.facecolor": "#0E1726",
        "axes.facecolor": "#0E1726",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#E2E8F0",
        "xtick.color": "#94A3B8",
        "ytick.color": "#94A3B8",
        "text.color": "#F8FAFC",
        "grid.color": "#1E293B",
    }
)


def main() -> None:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <p class="sidebar-brand-title">🏦 Credit Risk EDA</p>
            <div class="sidebar-pill">• EDUCATIONAL PORTFOLIO PROJECT</div>
            <div style="font-size:0.78rem;color:#7DD3FC;margin-top:0.35rem;">
                De-identified • Synthetic Data
            </div>
        </div>
        <div class="nav-label">Navigation</div>
        """,
        unsafe_allow_html=True,
    )

    nav_items = [
        ("💼  Portfolio Overview", "Portfolio Overview"),
        ("📋  Data Quality & Profile", "Data Quality & Profile"),
        ("📊  Risk Segmentation & Stats", "Risk Segmentation & Stats"),
        ("📈  Baseline Risk Model", "Baseline Risk Model"),
        ("📥  Export Center", "Export Center"),
    ]

    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Portfolio Overview"

    for label, target in nav_items:
        is_active = st.session_state["nav_page"] == target
        if st.sidebar.button(
            label,
            key=f"nav_{target}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["nav_page"] = target
            st.rerun()

    page = st.session_state["nav_page"]
    df = st.session_state.get("credit_df")

    # --- Portfolio Overview ---
    if page == "Portfolio Overview":
        st.markdown(
            """
            <div class="hero-card">
                <div class="badge">EDUCATIONAL • NON-PRODUCTION CREDIT RISK EDA</div>
                <h1 style="margin:0.2rem 0;color:#F8FAFC;">Financial Risk Analysis Workbench</h1>
                <p style="color:#CBD5E1;margin-bottom:0;">
                    Validate default targets, inspect eligible portfolio denominators, compare subgroup default rates,
                    and evaluate a leakage-safe Logistic Regression baseline.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.warning(
            "**Disclaimer:** Strictly for educational analysis and portfolio demonstration. "
            "Do NOT use this application to approve/reject real loans, set interest rates, or make decisions about individuals."
        )

        col_up, col_gen = st.columns([2, 1])
        with col_up:
            uploaded = st.file_uploader("Upload permitted loan/credit CSV", type=["csv"])
        with col_gen:
            st.write("")
            if st.button("Load Synthetic Sample Data", use_container_width=True):
                path = generate_sample_credit_data(SAMPLE_CREDIT_PATH, n_rows=360, seed=DEFAULT_SEED)
                st.session_state["credit_df"] = load_csv(path)
                st.success(f"Loaded synthetic sample dataset (`{path.name}`, 360 records).")
                st.rerun()

        if uploaded is not None:
            try:
                st.session_state["credit_df"] = load_csv(uploaded)
                st.success("CSV uploaded successfully.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

        if df is not None and not df.empty:
            summary = compute_portfolio_summary(df, target_col=TARGET_COL)
            if "error" in summary:
                st.error(summary["error"])
                return

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Eligible Records", f"{summary['eligible_records']:,}")
            c2.metric("Defaults (label=1)", f"{summary['default_count']:,}")
            c3.metric("Non-Defaults (label=0)", f"{summary['non_default_count']:,}")
            c4.metric(
                "Default Rate",
                f"{summary['default_rate_pct']}%" if summary["default_rate_pct"] is not None else "N/A",
            )
            st.caption(
                f"Denominator: {summary['eligible_records']} eligible records with valid binary `default_label` "
                f"(excluded/unknown labels: {summary['unknown_labels']})."
            )

            v1, v2 = st.columns(2)
            with v1:
                st.subheader("Class Balance (Default vs Non-Default)")
                fig, ax = plt.subplots(figsize=(5.5, 3.6))
                ax.pie(
                    [summary["non_default_count"], summary["default_count"]],
                    labels=["Non-Default (0)", "Default (1)"],
                    autopct="%1.1f%%",
                    startangle=90,
                    colors=["#0284C7", "#D97706"],
                    wedgeprops=dict(width=0.45, edgecolor="#0E1726", linewidth=2),
                    textprops={"color": "#F8FAFC", "fontsize": 10},
                )
                st.pyplot(fig)

            with v2:
                if "dti_ratio_pct" in df.columns:
                    st.subheader("DTI Ratio Distribution by Outcome")
                    fig2, ax2 = plt.subplots(figsize=(5.5, 3.6))
                    sns.histplot(
                        data=df[df[TARGET_COL].isin([0, 1])],
                        x="dti_ratio_pct",
                        hue=TARGET_COL,
                        kde=True,
                        palette={0: "#0284C7", 1: "#D97706"},
                        ax=ax2,
                    )
                    ax2.set_xlabel("Debt-to-Income Ratio (%)")
                    st.pyplot(fig2)

            st.subheader("Preview (First 10 Records)")
            st.dataframe(df.head(10), use_container_width=True)

    # --- Data Quality & Profile ---
    elif page == "Data Quality & Profile":
        st.title("Data Quality & Schema Profile")
        if df is None or df.empty:
            st.info("Load a dataset on **Portfolio Overview** first.")
            return

        profile = build_data_profile(df)
        dups = int(df.duplicated().sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", len(df))
        c2.metric("Duplicate Rows", dups)
        c3.metric("Missing Cells", int(df.isna().sum().sum()))

        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.subheader("Missing Percentage by Column")
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            sns.barplot(
                data=profile.sort_values("missing_pct", ascending=False),
                x="missing_pct",
                y="column",
                color="#D97706",
                ax=ax,
            )
            ax.set_xlabel("Missing (%)")
            ax.set_ylabel("")
            ax.grid(axis="x", alpha=0.4)
            st.pyplot(fig)
        with col2:
            st.subheader("Column Profile")
            st.dataframe(profile, use_container_width=True)

    # --- Risk Segmentation & Stats ---
    elif page == "Risk Segmentation & Stats":
        st.title("Group Default Rates & Statistical Association")
        if df is None or df.empty:
            st.info("Load a dataset on **Portfolio Overview** first.")
            return

        cat_cols = [c for c in df.select_dtypes(exclude="number").columns if c != ID_COL]
        if not cat_cols:
            st.warning("No categorical grouping columns found.")
            return

        sel_grp = st.selectbox("Select Grouping Variable", cat_cols)
        grp_df = default_rate_by_group(df, sel_grp, target_col=TARGET_COL, min_display=MIN_SUBGROUP_DISPLAY)
        st.session_state["last_group_df"] = grp_df

        col1, col2 = st.columns([1.2, 1])
        with col1:
            st.subheader(f"Default Rate (%) by {sel_grp}")
            fig, ax = plt.subplots(figsize=(6.5, 3.8))
            sns.barplot(data=grp_df, x="default_rate_pct", y=sel_grp, color="#D97706", ax=ax)
            ax.set_xlabel("Default Rate (%)")
            ax.set_ylabel("")
            ax.grid(axis="x", alpha=0.4)
            st.pyplot(fig)
        with col2:
            st.subheader("Denominators & Counts")
            st.dataframe(grp_df, use_container_width=True)

        st.subheader("Chi-Square Test of Independence")
        chi_res = run_chi_square_association(df, sel_grp, target_col=TARGET_COL)
        st.session_state["last_chi_res"] = chi_res
        if "error" in chi_res:
            st.error(chi_res["error"])
        else:
            st.json(chi_res)

    # --- Baseline Risk Model ---
    elif page == "Baseline Risk Model":
        st.title("Leakage-Safe Logistic Regression Baseline")
        if df is None or df.empty:
            st.info("Load a dataset on **Portfolio Overview** first.")
            return

        st.caption(
            "Preprocessing (imputation, scaling, one-hot encoding) is fitted ONLY on training data inside an sklearn Pipeline."
        )

        num_candidates = [c for c in df.select_dtypes(include="number").columns if c != TARGET_COL]
        cat_candidates = [c for c in df.select_dtypes(exclude="number").columns if c != ID_COL]

        c1, c2 = st.columns(2)
        sel_num = c1.multiselect("Numeric Predictors", num_candidates, default=num_candidates)
        sel_cat = c2.multiselect("Categorical Predictors", cat_candidates, default=cat_candidates)

        t1, t2 = st.columns(2)
        test_size = t1.slider("Held-out Test Split", 0.15, 0.40, 0.25, 0.05)
        threshold = t2.slider("Classification Threshold", 0.10, 0.90, 0.50, 0.05)

        if st.button("Train & Evaluate Baseline Model"):
            res = train_baseline_logistic(
                df,
                numeric_features=sel_num,
                categorical_features=sel_cat,
                target_col=TARGET_COL,
                test_size=test_size,
                threshold=threshold,
                random_state=DEFAULT_SEED,
            )
            if "error" in res:
                st.error(res["error"])
            else:
                st.session_state["risk_model_res"] = res

        res = st.session_state.get("risk_model_res")
        if res:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("ROC-AUC", res["roc_auc"])
            m2.metric("PR-AUC", res["pr_auc"])
            m3.metric("Precision", res["precision"])
            m4.metric("Recall", res["recall"])
            m5.metric("F1 Score", res["f1"])

            g1, g2, g3 = st.columns(3)
            with g1:
                st.subheader("Confusion Matrix")
                fig_cm, ax_cm = plt.subplots(figsize=(4.4, 3.6))
                sns.heatmap(
                    res["confusion_matrix"],
                    annot=True,
                    fmt="d",
                    cmap="YlOrBr",
                    xticklabels=["Pred 0", "Pred 1"],
                    yticklabels=["True 0", "True 1"],
                    ax=ax_cm,
                )
                st.pyplot(fig_cm)

            with g2:
                st.subheader("ROC Curve")
                fpr, tpr, _ = roc_curve(res["y_test"], res["y_prob"])
                fig_roc, ax_roc = plt.subplots(figsize=(4.4, 3.6))
                ax_roc.plot(fpr, tpr, color="#D97706", lw=2, label=f"AUC = {res['roc_auc']}")
                ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#64748B")
                ax_roc.set_xlabel("False Positive Rate")
                ax_roc.set_ylabel("True Positive Rate")
                ax_roc.legend(facecolor="#0E1726", edgecolor="#334155")
                st.pyplot(fig_roc)

            with g3:
                st.subheader("Precision-Recall Curve")
                prec, rec, _ = precision_recall_curve(res["y_test"], res["y_prob"])
                fig_pr, ax_pr = plt.subplots(figsize=(4.4, 3.6))
                ax_pr.plot(rec, prec, color="#0284C7", lw=2, label=f"PR-AUC = {res['pr_auc']}")
                ax_pr.set_xlabel("Recall")
                ax_pr.set_ylabel("Precision")
                ax_pr.legend(facecolor="#0E1726", edgecolor="#334155")
                st.pyplot(fig_pr)

    # --- Export Center ---
    elif page == "Export Center":
        st.title("Reproducible Exports")
        if df is None or df.empty:
            st.info("Load a dataset on **Portfolio Overview** first.")
            return

        profile = build_data_profile(df)
        st.download_button(
            "Download financial_risk_data_profile.csv",
            data=df_to_csv_bytes(profile),
            file_name="financial_risk_data_profile.csv",
            mime="text/csv",
        )

        summary = compute_portfolio_summary(df, target_col=TARGET_COL)
        if "error" not in summary:
            st.download_button(
                "Download portfolio_summary.csv",
                data=df_to_csv_bytes(pd.DataFrame([summary])),
                file_name="portfolio_summary.csv",
                mime="text/csv",
            )

        if "last_group_df" in st.session_state:
            st.download_button(
                "Download default_rate_by_group.csv",
                data=df_to_csv_bytes(st.session_state["last_group_df"]),
                file_name="default_rate_by_group.csv",
                mime="text/csv",
            )

        if "risk_model_res" in st.session_state:
            m = st.session_state["risk_model_res"]
            metrics_row = {
                k: m[k] for k in ["n_train", "n_test", "threshold", "roc_auc", "pr_auc", "precision", "recall", "f1"]
            }
            st.download_button(
                "Download model_metrics.csv",
                data=df_to_csv_bytes(pd.DataFrame([metrics_row])),
                file_name="model_metrics.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()