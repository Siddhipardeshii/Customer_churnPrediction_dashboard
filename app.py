import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats
import numpy as np


st.set_page_config(page_title="Telecom Dashboard", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
PALETTE = ["#7C3AED", "#06B6D4", "#F43F5E", "#F59E0B", "#22C55E"]


def apply_custom_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg-main: #070B14;
            --bg-surface: #0F172A;
            --bg-card: #111827;
            --bg-card-hover: #1A2436;
            --text-primary: #E6EAF2;
            --text-secondary: #9AA4B2;
            --line-soft: rgba(230,234,242,0.10);
            --shadow-strong: 0 16px 40px rgba(0,0,0,0.45);
        }
        .stApp {
            background-color: var(--bg-main);
            color: var(--text-primary);
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }
        section[data-testid="stSidebar"] {
            background-color: #0C1322;
            border-right: 1px solid var(--line-soft);
        }
        .stButton>button {
            border-radius: 12px;
            border: 1px solid rgba(124, 58, 237, 0.45);
            background: linear-gradient(135deg, #7C3AED, #06B6D4);
            color: #F8FAFC;
            font-weight: 600;
            padding: 0.45rem 1rem;
            transition: all 0.2s ease-in-out;
            box-shadow: 0 8px 20px rgba(6, 182, 212, 0.20);
        }
        .stButton>button:hover {
            filter: brightness(1.06);
            border: 1px solid rgba(6, 182, 212, 0.8);
            transform: translateY(-1px);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--line-soft);
            border-radius: 12px;
            overflow: hidden;
            background-color: var(--bg-card);
            box-shadow: var(--shadow-strong);
        }
        .main-title {
            font-size: 2.35rem;
            font-weight: 800;
            line-height: 1.2;
            color: #F8FAFC;
            margin: 0.25rem 0 0.45rem 0;
            letter-spacing: 0.2px;
            text-shadow: 0 2px 12px rgba(0, 0, 0, 0.55);
            padding: 0.45rem 0.65rem;
            background: rgba(17, 24, 39, 0.35);
            border-radius: 10px;
            display: inline-block;
        }
        .subtitle {
            color: var(--text-secondary);
            margin-bottom: 1rem;
            font-size: 1rem;
            text-shadow: 0 1px 8px rgba(0, 0, 0, 0.45);
        }
        .card {
            background-color: #1C1F26;
            padding: 20px;
            border-radius: 15px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.6);
            text-align: center;
            color: #EAEAEA;
        }
        .kpi-card {
            border-radius: 16px;
            padding: 1rem 0.95rem;
            text-align: center;
            color: var(--text-primary);
            box-shadow: var(--shadow-strong);
            border: 1px solid rgba(255, 255, 255, 0.05);
            margin-bottom: 0.4rem;
            background-color: var(--bg-card);
            transition: transform 0.18s ease, background-color 0.18s ease;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            background-color: var(--bg-card-hover);
        }
        .kpi-title {
            font-size: 0.92rem;
            opacity: 0.92;
            color: var(--text-secondary);
        }
        .kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            margin-top: 0.25rem;
            color: var(--text-primary);
        }
        .provider-badge {
            border-radius: 12px;
            padding: 0.8rem 1rem;
            text-align: center;
            font-weight: 600;
            margin-bottom: 0.7rem;
        }
        .good {
            background: rgba(16, 185, 129, 0.18);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #bbf7d0;
        }
        .bad {
            background: rgba(239, 68, 68, 0.18);
            border: 1px solid rgba(239, 68, 68, 0.45);
            color: #fecaca;
        }
        hr {
            border: none;
            height: 1px;
            background: var(--line-soft);
            margin: 1rem 0 1.2rem;
        }
        h1, h2, h3 {
            color: var(--text-primary);
        }
        p, label, .stCaption {
            color: var(--text-secondary);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def resolve_path(*candidates: str) -> Path | None:
    for candidate in candidates:
        p = BASE_DIR / candidate
        if p.exists():
            return p
    return None


def safe_run_script(script_name: str) -> bool:
    script_path = BASE_DIR / script_name
    if not script_path.exists():
        st.error(f"`{script_name}` not found in project root.")
        return False
    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        st.success(f"{script_name} executed successfully.")
        if result.stdout.strip():
            with st.expander("Execution log"):
                st.code(result.stdout)
        return True

    st.error(f"{script_name} failed with exit code {result.returncode}.")
    error_log = "\n".join(part for part in [result.stdout.strip(), result.stderr.strip()] if part)
    if error_log:
        with st.expander("Failure details"):
            st.code(error_log)
    return False


def display_images_from_folder(folder_path: Path) -> None:
    if not folder_path.exists():
        st.info("No plots folder found yet. Run the script first.")
        return

    image_files = sorted([p for p in folder_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if not image_files:
        st.info("No images found in plots folder.")
        return

    for image_path in image_files:
        st.image(str(image_path), caption=image_path.name, width="stretch")


def style_figure(fig):
    fig.update_layout(
        template="plotly_dark",
        font=dict(size=14),
        font_color="#E6EAF2",
        plot_bgcolor="#0F172A",
        paper_bgcolor="#070B14",
        margin=dict(l=20, r=20, t=60, b=20),
        showlegend=False,
        colorway=PALETTE,
    )
    fig.update_xaxes(showgrid=False, color="#9AA4B2")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(154,164,178,0.16)", color="#9AA4B2")
    return fig


def render_kpi_card(title: str, value: str, icon: str, bg_color: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left:4px solid {bg_color};">
            <div class="kpi-title">{icon} {title}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_dashboard_df() -> pd.DataFrame | None:
    data_path = resolve_path("data/final_provider_month_dataset.csv", "final_provider_month_dataset.csv")
    if data_path is None:
        return None
    return pd.read_csv(data_path)


def get_cleaned_df() -> pd.DataFrame | None:
    cleaned_candidates = [
        "data/final_review_dataset_cleaned.csv",
        "data/clean_reviews.csv",
        "data/final_review_dataset.csv",
        "final_review_dataset_cleaned.csv",
        "clean_reviews.csv",
        "final_review_dataset.csv",
    ]
    cleaned_path = resolve_path(*cleaned_candidates)
    if cleaned_path is None:
        return None
    return pd.read_csv(cleaned_path)


def get_forecast_insights(provider_name: str) -> dict | None:
    forecast_path = BASE_DIR / f"{provider_name.lower()}_future_forecast.csv"
    if not forecast_path.exists():
        return None

    forecast_df = pd.read_csv(forecast_path)
    if forecast_df.empty or "yhat" not in forecast_df.columns:
        return None

    forecast_df["ds"] = pd.to_datetime(forecast_df["ds"], errors="coerce")
    forecast_df = forecast_df.dropna(subset=["ds", "yhat"]).sort_values("ds")
    if forecast_df.empty:
        return None

    tail = forecast_df.tail(7) if len(forecast_df) >= 7 else forecast_df.copy()
    start_val = float(tail["yhat"].iloc[0])
    end_val = float(tail["yhat"].iloc[-1])
    avg_pred = float(tail["yhat"].mean())
    change = end_val - start_val
    threshold = max(abs(start_val) * 0.08, 0.05)

    if change > threshold:
        trend = "Increasing"
        message = "Churn is rising in the latest forecast window."
        level = "error"
    elif change < -threshold:
        trend = "Decreasing"
        message = "Churn is improving with a downward forecast trend."
        level = "success"
    else:
        trend = "Stable"
        message = "Churn is relatively stable over the recent forecast period."
        level = "warning"

    peak_row = tail.loc[tail["yhat"].idxmax()]
    peak_period = peak_row["ds"].strftime("%Y-%m-%d")

    return {
        "trend": trend,
        "message": message,
        "level": level,
        "avg_predicted_churn": avg_pred,
        "peak_period": peak_period,
    }


apply_custom_css()

st.markdown('<div class="main-title">📊 Telecom Churn Analysis Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Interactive end-to-end UI for cleaning, EDA, modeling, forecasting, and business insights.</div>',
    unsafe_allow_html=True,
)
st.markdown("---")

section = st.sidebar.radio(
    "Navigation",
    ["Data Cleaning", "EDA", "Model", "Forecasting", "Business Dashboard", "Hypothesis Testing"],
)

if section == "Data Cleaning":
    st.header("🧹 Data Cleaning")
    if not (BASE_DIR / "data_cleaning.py").exists():
        st.warning("`data_cleaning.py` is missing. Add it to run this step.")

    if st.button("Run Data Cleaning"):
        safe_run_script("data_cleaning.py")

    st.markdown("---")
    st.subheader("Cleaned Dataset Preview")
    cleaned_df = get_cleaned_df()
    if cleaned_df is None:
        st.info("No cleaned dataset found yet.")
    else:
        st.dataframe(cleaned_df.head(10), width="stretch")

elif section == "EDA":
    st.header("📈 Exploratory Data Analysis")
    if st.button("Run EDA"):
        safe_run_script("eda.py")

    st.markdown("---")
    st.subheader("🖼️ EDA Plots")
    display_images_from_folder(BASE_DIR / "plots")

elif section == "Model":
    st.header("🤖 Machine Learning Models")
    if st.button("Run Models"):
        safe_run_script("model.py")

    st.markdown("---")
    scores_path = resolve_path("outputs/model_scores.csv", "model_scores.csv")
    if scores_path is not None:
        st.subheader("📊 Model Scores")
        scores_df = pd.read_csv(scores_path)
        st.dataframe(scores_df, width="stretch")
    else:
        st.info("`model_scores.csv` not found yet.")

    st.markdown("---")
    st.subheader("🧠 Model Visualizations")
    model_img_1 = BASE_DIR / "plots" / "model_accuracy_comparison.png"
    model_img_2 = BASE_DIR / "plots" / "confusion_matrix.png"
    col1, col2 = st.columns(2)
    with col1:
        if model_img_1.exists():
            st.image(str(model_img_1), caption="Model Accuracy Comparison", width="stretch")
        else:
            st.info("`plots/model_accuracy_comparison.png` not found.")
    with col2:
        if model_img_2.exists():
            st.image(str(model_img_2), caption="Confusion Matrix", width="stretch")
        else:
            st.info("`plots/confusion_matrix.png` not found.")

elif section == "Forecasting":
    st.header("📈 Provider Forecasting")
    provider = st.selectbox("Select Provider", ["Airtel", "Jio", "Vi"])

    if st.button("Run Forecast"):
        with st.spinner("Running forecasting..."):
            try:
                from project import run_forecasting
            except ModuleNotFoundError as exc:
                st.error(f"Missing dependency: {exc.name}. Install forecasting dependencies and retry.")
                st.stop()

            metrics = run_forecasting(provider)
            st.session_state["forecast_metrics"] = metrics

        st.success(f"Forecast completed for {provider}.")

    if "forecast_metrics" in st.session_state:
        st.subheader("Forecast Metrics")
        st.json(st.session_state["forecast_metrics"])

    st.markdown("---")
    st.subheader("🖼️ Forecast Visuals")
    provider_slug = provider.lower()
    trend_img = BASE_DIR / f"{provider_slug}_trend.png"
    prophet_img = BASE_DIR / f"{provider_slug}_prophet_forecast.png"
    avf_img = BASE_DIR / f"{provider_slug}_actual_vs_forecast.png"
    c1, c2, c3 = st.columns(3)
    with c1:
        if trend_img.exists():
            st.image(str(trend_img), caption="Trend Plot", width="stretch")
        else:
            st.info("Trend plot not found yet.")
    with c2:
        if prophet_img.exists():
            st.image(str(prophet_img), caption="Prophet Forecast", width="stretch")
        else:
            st.info("Prophet forecast plot not found yet.")
    with c3:
        if avf_img.exists():
            st.image(str(avf_img), caption="Actual vs Forecast", width="stretch")
        else:
            st.info("Actual vs forecast plot not found yet.")

    st.markdown("---")
    st.subheader("📈 Forecast Insights")
    insights = get_forecast_insights(provider)
    if insights is None:
        st.info("Run forecast first to generate insight-ready files.")
    else:
        if insights["level"] == "success":
            st.success(insights["message"])
        elif insights["level"] == "warning":
            st.warning(insights["message"])
        else:
            st.error(insights["message"])

        i1, i2, i3 = st.columns(3)
        i1.metric("Trend Direction", insights["trend"])
        i2.metric("Avg Predicted Churn", f'{insights["avg_predicted_churn"]:.2f}')
        i3.metric("Peak Churn Period", insights["peak_period"])

elif section == "Business Dashboard":
    st.header("📊 Business Dashboard")
    df = get_dashboard_df()
    if df is None:
        st.error("`final_provider_month_dataset.csv` not found.")
        st.stop()

    st.sidebar.subheader("Dashboard Filters")
    provider_values = sorted(df["provider"].dropna().unique().tolist())
    selected_providers = st.sidebar.multiselect("Select Providers", provider_values, default=provider_values)
    filtered_df = df[df["provider"].isin(selected_providers)].copy() if selected_providers else df.copy()

    if filtered_df.empty:
        st.warning("No records for selected provider filters.")
        st.stop()

    st.subheader("⚡ KPI Overview")
    total_reviews = int(filtered_df["total_reviews"].sum()) if "total_reviews" in filtered_df else 0
    avg_rating = float(filtered_df["avg_rating"].mean()) if "avg_rating" in filtered_df else 0.0
    avg_sentiment = float(filtered_df["avg_sentiment"].mean()) if "avg_sentiment" in filtered_df else 0.0
    strong_churn_pct = float(filtered_df["strong_churn_ratio"].mean() * 100) if "strong_churn_ratio" in filtered_df else 0.0
    complaint_rate = float(filtered_df["complaint_rate_per_100k"].mean()) if "complaint_rate_per_100k" in filtered_df else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Total Reviews", f"{total_reviews:,}", "📊", "#06B6D4")
    with k2:
        render_kpi_card("Avg Rating", f"{avg_rating:.2f}", "⭐", "#22C55E")
    with k3:
        render_kpi_card("Avg Sentiment", f"{avg_sentiment:.3f}", "🙂", "#7C3AED")
    with k4:
        render_kpi_card("Strong Churn %", f"{strong_churn_pct:.2f}%", "📉", "#F43F5E")
    with k5:
        render_kpi_card("Complaint Rate/100k", f"{complaint_rate:.2f}", "⚠️", "#F59E0B")

    st.markdown("---")
    st.subheader("🏆 Best vs Worst Provider")
    if {"provider", "avg_rating", "strong_churn_ratio"}.issubset(filtered_df.columns):
        rank_df = filtered_df.copy()
        rank_df["composite_score"] = rank_df["avg_rating"] - (rank_df["strong_churn_ratio"] * 5.0)
        best_provider = rank_df.loc[rank_df["composite_score"].idxmax(), "provider"]
        worst_provider = rank_df.loc[rank_df["composite_score"].idxmin(), "provider"]
        b1, b2 = st.columns(2)
        with b1:
            st.markdown(
                f'<div class="provider-badge good">✅ Best Performing Provider: {best_provider}</div>',
                unsafe_allow_html=True,
            )
        with b2:
            st.markdown(
                f'<div class="provider-badge bad">⚠️ Needs Attention: {worst_provider}</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.subheader("📌 Provider Comparison")
    c1, c2 = st.columns(2)
    with c1:
        if {"provider", "avg_rating"}.issubset(filtered_df.columns):
            fig_rating = px.bar(filtered_df, x="provider", y="avg_rating", color="provider", color_discrete_sequence=PALETTE, title="Avg Rating by Provider")
            st.plotly_chart(style_figure(fig_rating), width="stretch")
        if {"provider", "strong_churn_ratio"}.issubset(filtered_df.columns):
            fig_churn = px.bar(filtered_df, x="provider", y="strong_churn_ratio", color="provider", color_discrete_sequence=PALETTE, title="Strong Churn Ratio")
            st.plotly_chart(style_figure(fig_churn), width="stretch")
    with c2:
        if {"provider", "avg_sentiment"}.issubset(filtered_df.columns):
            fig_sent = px.bar(filtered_df, x="provider", y="avg_sentiment", color="provider", color_discrete_sequence=PALETTE, title="Avg Sentiment by Provider")
            st.plotly_chart(style_figure(fig_sent), width="stretch")
        if {"provider", "complaint_rate_per_100k"}.issubset(filtered_df.columns):
            fig_complaint = px.bar(filtered_df, x="provider", y="complaint_rate_per_100k", color="provider", color_discrete_sequence=PALETTE, title="Complaint Rate per 100k")
            st.plotly_chart(style_figure(fig_complaint), width="stretch")

    st.caption("Insight: Jio currently shows stronger sentiment and lower churn pressure in this snapshot.")

    st.markdown("---")
    st.subheader("⚠️ Issue Analysis")
    issue_cols = ["network_issue_ratio", "billing_issue_ratio", "support_issue_ratio", "app_issue_ratio"]
    available_issue_cols = [c for c in issue_cols if c in filtered_df.columns]
    if {"provider"}.issubset(filtered_df.columns) and available_issue_cols:
        issue_long = filtered_df.melt(
            id_vars=["provider"],
            value_vars=available_issue_cols,
            var_name="Issue Type",
            value_name="Ratio",
        )
        fig_issues = px.bar(
            issue_long,
            x="provider",
            y="Ratio",
            color="Issue Type",
            barmode="group",
            color_discrete_sequence=PALETTE,
            title="Issue Ratios by Provider",
        )
        fig_issues.update_layout(showlegend=True)
        st.plotly_chart(style_figure(fig_issues), width="stretch")
    else:
        st.info("Issue columns not available in dataset.")

    st.markdown("---")
    st.subheader("📄 Summary Table")
    st.dataframe(filtered_df.copy(), width="stretch")

    st.markdown("---")
    st.subheader("🧠 Dynamic Insights")
    insights_col1, insights_col2, insights_col3 = st.columns(3)
    if {"provider", "strong_churn_ratio"}.issubset(filtered_df.columns):
        top_churn = filtered_df.loc[filtered_df["strong_churn_ratio"].idxmax(), "provider"]
        insights_col1.error(f"Highest Churn Provider: **{top_churn}**")
    if {"provider", "avg_rating"}.issubset(filtered_df.columns):
        low_rating = filtered_df.loc[filtered_df["avg_rating"].idxmin(), "provider"]
        insights_col2.warning(f"Lowest Rated Provider: **{low_rating}**")
    if {"provider", "complaint_rate_per_100k"}.issubset(filtered_df.columns):
        high_complaint = filtered_df.loc[filtered_df["complaint_rate_per_100k"].idxmax(), "provider"]
        insights_col3.info(f"Highest Complaint Rate: **{high_complaint}**")

    st.markdown("---")
    st.subheader("🔍 Churn Risk Classification")
    churn_threshold = st.slider("Churn Risk Threshold (%)", 1, 100, 10)
    if {"provider", "strong_churn_ratio"}.issubset(filtered_df.columns):
        risk_df = filtered_df[["provider", "strong_churn_ratio"]].copy()
        risk_df["strong_churn_pct"] = risk_df["strong_churn_ratio"] * 100
        high_cutoff = churn_threshold
        medium_cutoff = churn_threshold / 2

        def classify_risk(churn_pct: float) -> str:
            if churn_pct >= high_cutoff:
                return "High"
            if churn_pct >= medium_cutoff:
                return "Medium"
            return "Low"

        risk_df["risk_level"] = risk_df["strong_churn_pct"].apply(classify_risk)
        st.dataframe(risk_df, width="stretch")

elif section == "Hypothesis Testing":
    st.header("🧪 Hypothesis Testing")
    st.markdown(
        '<div class="subtitle">Statistical tests to validate key business assumptions about telecom churn and customer behaviour.</div>',
        unsafe_allow_html=True,
    )

    df = get_cleaned_df()
    if df is None:
        st.error("Cleaned dataset not found. Run Data Cleaning first.")
        st.stop()

    # ---------- helpers ----------
    def result_badge(reject: bool) -> str:
        if reject:
            return '<span style="background:rgba(239,68,68,0.18);border:1px solid rgba(239,68,68,0.5);color:#fca5a5;padding:2px 10px;border-radius:8px;font-weight:600;">Reject H₀</span>'
        return '<span style="background:rgba(34,197,94,0.18);border:1px solid rgba(34,197,94,0.5);color:#bbf7d0;padding:2px 10px;border-radius:8px;font-weight:600;">Fail to Reject H₀</span>'

    def sig_level_badge(p: float) -> str:
        if p < 0.001:
            return "p < 0.001 ⭐⭐⭐"
        if p < 0.01:
            return "p < 0.01 ⭐⭐"
        if p < 0.05:
            return "p < 0.05 ⭐"
        return f"p = {p:.4f}"

    alpha = st.sidebar.slider("Significance Level (α)", 0.01, 0.10, 0.05, step=0.01)
    providers = sorted(df["provider"].dropna().unique().tolist())

    tabs = st.tabs([
        "1 · Rating vs Churn",
        "2 · Sentiment vs Churn",
        "3 · Provider Ratings",
        "4 · Reply Effect",
        "5 · Issue Type vs Churn",
        "6 · Rating Normality",
        "7 · Custom Test",
    ])

    # ── Test 1: Rating vs Churn (Mann-Whitney U) ──────────────────────────────
    with tabs[0]:
        st.subheader("H₁ · Do churn users leave lower ratings?")
        st.markdown("""
**H₀:** There is no significant difference in ratings between churned and non-churned users.  
**H₁:** Churned users give significantly lower ratings.  
**Test:** Mann-Whitney U (non-parametric, for ordinal rating data)
""")
        churn_ratings    = df[df["churn_intent_label"] == 1]["rating"].dropna()
        no_churn_ratings = df[df["churn_intent_label"] == 0]["rating"].dropna()

        if len(churn_ratings) > 1 and len(no_churn_ratings) > 1:
            u_stat, p_val = stats.mannwhitneyu(churn_ratings, no_churn_ratings, alternative="less")
            reject = p_val < alpha

            col1, col2, col3 = st.columns(3)
            col1.metric("U Statistic", f"{u_stat:,.0f}")
            col2.metric("p-value", sig_level_badge(p_val))
            col3.markdown(f"**Result** {result_badge(reject)}", unsafe_allow_html=True)

            st.markdown(
                f"{'✅ Evidence supports that churned users rate significantly lower.' if reject else '⚠️ No significant rating difference detected between groups.'}"
            )

            fig = px.box(
                df[df["churn_intent_label"].isin([0, 1])],
                x=df[df["churn_intent_label"].isin([0, 1])]["churn_intent_label"].map({0: "Not Churned", 1: "Churned"}),
                y="rating",
                color=df[df["churn_intent_label"].isin([0, 1])]["churn_intent_label"].map({0: "Not Churned", 1: "Churned"}),
                color_discrete_sequence=["#22C55E", "#F43F5E"],
                title="Rating Distribution: Churned vs Not Churned",
                labels={"x": "Group", "y": "Rating"},
            )
            st.plotly_chart(style_figure(fig), use_container_width=True)
        else:
            st.warning("Insufficient data to perform this test.")

    # ── Test 2: Sentiment vs Churn (Point-Biserial) ───────────────────────────
    with tabs[1]:
        st.subheader("H₂ · Is sentiment score correlated with churn intent?")
        st.markdown("""
**H₀:** Sentiment score has no significant correlation with churn intent.  
**H₁:** Lower sentiment scores are significantly associated with churn intent.  
**Test:** Point-Biserial Correlation
""")
        valid = df[["sentiment_score", "churn_intent_label"]].dropna()
        valid = valid[valid["churn_intent_label"].isin([0, 1])]

        if len(valid) > 2:
            corr, p_val = stats.pointbiserialr(valid["churn_intent_label"], valid["sentiment_score"])
            reject = p_val < alpha

            col1, col2, col3 = st.columns(3)
            col1.metric("Correlation (r)", f"{corr:.4f}")
            col2.metric("p-value", sig_level_badge(p_val))
            col3.markdown(f"**Result** {result_badge(reject)}", unsafe_allow_html=True)

            direction = "negative" if corr < 0 else "positive"
            st.markdown(
                f"{'✅ Significant ' + direction + ' correlation — sentiment reliably signals churn intent.' if reject else '⚠️ Correlation not statistically significant at this α level.'}"
            )

            fig = px.violin(
                valid,
                x=valid["churn_intent_label"].map({0: "Not Churned", 1: "Churned"}),
                y="sentiment_score",
                color=valid["churn_intent_label"].map({0: "Not Churned", 1: "Churned"}),
                color_discrete_sequence=["#06B6D4", "#F43F5E"],
                box=True,
                title="Sentiment Score Distribution by Churn Intent",
            )
            st.plotly_chart(style_figure(fig), use_container_width=True)
        else:
            st.warning("Insufficient data for this test.")

    # ── Test 3: Provider Rating Differences (Kruskal-Wallis) ─────────────────
    with tabs[2]:
        st.subheader("H₃ · Do ratings differ significantly across providers?")
        st.markdown("""
**H₀:** All providers receive similar ratings on average.  
**H₁:** At least one provider receives significantly different ratings.  
**Test:** Kruskal-Wallis H (non-parametric ANOVA for multiple groups)
""")
        provider_groups = [df[df["provider"] == p]["rating"].dropna() for p in providers]
        provider_groups = [g for g in provider_groups if len(g) > 1]

        if len(provider_groups) >= 2:
            h_stat, p_val = stats.kruskal(*provider_groups)
            reject = p_val < alpha

            col1, col2, col3 = st.columns(3)
            col1.metric("H Statistic", f"{h_stat:.4f}")
            col2.metric("p-value", sig_level_badge(p_val))
            col3.markdown(f"**Result** {result_badge(reject)}", unsafe_allow_html=True)

            st.markdown(
                f"{'✅ Providers differ significantly in user ratings — pairwise comparisons warranted.' if reject else '⚠️ No significant difference in ratings across providers.'}"
            )

            fig = px.box(
                df,
                x="provider",
                y="rating",
                color="provider",
                color_discrete_sequence=["#7C3AED", "#06B6D4", "#F59E0B"],
                title="Rating Distribution by Provider",
            )
            st.plotly_chart(style_figure(fig), use_container_width=True)

            if reject and len(providers) >= 2:
                st.markdown("#### Pairwise Mann-Whitney U (post-hoc)")
                rows = []
                for i in range(len(providers)):
                    for j in range(i + 1, len(providers)):
                        g1 = df[df["provider"] == providers[i]]["rating"].dropna()
                        g2 = df[df["provider"] == providers[j]]["rating"].dropna()
                        if len(g1) > 1 and len(g2) > 1:
                            u, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
                            rows.append({
                                "Provider A": providers[i],
                                "Provider B": providers[j],
                                "U Stat": round(u, 2),
                                "p-value": round(p, 4),
                                "Significant": "✅ Yes" if p < alpha else "❌ No",
                            })
                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.warning("Need at least 2 providers with data to run this test.")

    # ── Test 4: Reply Effect on Rating (Mann-Whitney U) ───────────────────────
    with tabs[3]:
        st.subheader("H₄ · Does receiving a reply improve user ratings?")
        st.markdown("""
**H₀:** Reviews with and without a reply have the same rating distribution.  
**H₁:** Reviews that received a reply have significantly higher ratings.  
**Test:** Mann-Whitney U
""")
        replied     = df[df["has_reply"] == 1]["rating"].dropna()
        not_replied = df[df["has_reply"] == 0]["rating"].dropna()

        if len(replied) > 1 and len(not_replied) > 1:
            u_stat, p_val = stats.mannwhitneyu(replied, not_replied, alternative="greater")
            reject = p_val < alpha

            col1, col2, col3 = st.columns(3)
            col1.metric("U Statistic", f"{u_stat:,.0f}")
            col2.metric("p-value", sig_level_badge(p_val))
            col3.markdown(f"**Result** {result_badge(reject)}", unsafe_allow_html=True)

            mean_replied     = replied.mean()
            mean_not_replied = not_replied.mean()
            col4, col5 = st.columns(2)
            col4.metric("Avg Rating (Replied)", f"{mean_replied:.2f}")
            col5.metric("Avg Rating (No Reply)", f"{mean_not_replied:.2f}")

            st.markdown(
                f"{'✅ Replying to reviews is associated with significantly higher ratings.' if reject else '⚠️ No statistically significant uplift in ratings from replies.'}"
            )

            plot_df = pd.DataFrame({
                "Group": ["Has Reply"] * len(replied) + ["No Reply"] * len(not_replied),
                "Rating": pd.concat([replied, not_replied]).values,
            })
            fig = px.histogram(
                plot_df, x="Rating", color="Group", barmode="overlay",
                color_discrete_sequence=["#22C55E", "#F43F5E"],
                title="Rating Distribution: Reply vs No Reply", opacity=0.75,
            )
            st.plotly_chart(style_figure(fig), use_container_width=True)
        else:
            st.warning("Insufficient data for this test.")

    # ── Test 5: Issue Type vs Churn (Chi-Square) ──────────────────────────────
    with tabs[4]:
        st.subheader("H₅ · Which issue types are most associated with churn?")
        st.markdown("""
**H₀:** Issue type flags are independent of churn intent.  
**H₁:** Certain issue types are significantly associated with higher churn intent.  
**Test:** Chi-Square Test of Independence (per issue type)
""")
        issue_cols = [
            ("Network Issue", "contains_network_issue"),
            ("Billing Issue", "contains_billing_issue"),
            ("Support Issue", "contains_support_issue"),
            ("App Bug",       "contains_app_bug_issue"),
            ("Pricing Issue", "contains_pricing_issue"),
        ]

        valid_df = df[df["churn_intent_label"].isin([0, 1])].copy()
        rows = []
        for label, col in issue_cols:
            if col not in valid_df.columns:
                continue
            ct = pd.crosstab(valid_df[col], valid_df["churn_intent_label"])
            if ct.shape == (2, 2):
                chi2, p, dof, _ = stats.chi2_contingency(ct)
                rows.append({
                    "Issue Type": label,
                    "Chi² Stat": round(chi2, 4),
                    "df": dof,
                    "p-value": round(p, 5),
                    "Significant": "✅ Yes" if p < alpha else "❌ No",
                    "Churn Rate (with issue)": f"{valid_df[valid_df[col]==1]['churn_intent_label'].mean()*100:.1f}%",
                    "Churn Rate (no issue)":   f"{valid_df[valid_df[col]==0]['churn_intent_label'].mean()*100:.1f}%",
                })

        if rows:
            result_df = pd.DataFrame(rows).sort_values("Chi² Stat", ascending=False)
            st.dataframe(result_df, use_container_width=True)

            sig_issues = result_df[result_df["Significant"] == "✅ Yes"]["Issue Type"].tolist()
            if sig_issues:
                st.success(f"✅ Significant churn associations found: **{', '.join(sig_issues)}**")
            else:
                st.warning("No issue types showed a statistically significant association with churn at this α level.")

            churn_rates = []
            for label, col in issue_cols:
                if col in valid_df.columns:
                    rate = valid_df[valid_df[col] == 1]["churn_intent_label"].mean() * 100
                    churn_rates.append({"Issue": label, "Churn Rate (%)": round(rate, 2)})
            if churn_rates:
                fig = px.bar(
                    pd.DataFrame(churn_rates), x="Issue", y="Churn Rate (%)",
                    color="Issue", color_discrete_sequence=["#7C3AED", "#06B6D4", "#F43F5E", "#F59E0B", "#22C55E"],
                    title="Churn Rate by Issue Type",
                )
                st.plotly_chart(style_figure(fig), use_container_width=True)
        else:
            st.warning("Issue columns not found in dataset.")

    # ── Test 6: Normality of Rating (Shapiro-Wilk / KS) ──────────────────────
    with tabs[5]:
        st.subheader("H₆ · Is user rating normally distributed?")
        st.markdown("""
**H₀:** The rating distribution is normal (Gaussian).  
**H₁:** The rating distribution is not normal.  
**Test:** Shapiro-Wilk (n ≤ 5000) or Kolmogorov-Smirnov (larger samples)
""")
        selected_prov = st.selectbox("Filter by Provider (optional)", ["All"] + providers)
        sub = df if selected_prov == "All" else df[df["provider"] == selected_prov]
        ratings = sub["rating"].dropna()

        if len(ratings) >= 3:
            sample = ratings if len(ratings) <= 5000 else ratings.sample(5000, random_state=42)
            test_name = "Shapiro-Wilk" if len(sample) <= 5000 else "Kolmogorov-Smirnov"

            if len(sample) <= 5000:
                stat, p_val = stats.shapiro(sample)
            else:
                stat, p_val = stats.kstest(sample, "norm", args=(sample.mean(), sample.std()))

            reject = p_val < alpha
            col1, col2, col3 = st.columns(3)
            col1.metric(f"{test_name} Stat", f"{stat:.4f}")
            col2.metric("p-value", sig_level_badge(p_val))
            col3.markdown(f"**Result** {result_badge(reject)}", unsafe_allow_html=True)

            skew = ratings.skew()
            kurt = ratings.kurt()
            s1, s2 = st.columns(2)
            s1.metric("Skewness", f"{skew:.3f}")
            s2.metric("Excess Kurtosis", f"{kurt:.3f}")

            st.markdown(
                f"{'✅ Ratings are **not** normally distributed — use non-parametric tests for rating comparisons.' if reject else '⚠️ Cannot reject normality — parametric tests may be appropriate.'}"
            )

            fig = px.histogram(
                ratings, nbins=5, title=f"Rating Distribution — {selected_prov}",
                color_discrete_sequence=["#7C3AED"],
            )
            fig.update_layout(bargap=0.1)
            st.plotly_chart(style_figure(fig), use_container_width=True)
        else:
            st.warning("Not enough data to test normality.")

    # ── Test 7: Custom Test ────────────────────────────────────────────────────
    with tabs[6]:
        st.subheader("🔧 Custom Hypothesis Test")
        st.markdown("Build your own test by selecting the variable, grouping column, and test type.")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        group_cols   = [c for c in ["provider", "sentiment_label", "churn_intent_label", "has_reply"] if c in df.columns]

        c1, c2 = st.columns(2)
        target_col = c1.selectbox("Numeric Variable", numeric_cols, index=numeric_cols.index("rating") if "rating" in numeric_cols else 0)
        group_col  = c2.selectbox("Grouping Column", group_cols)

        test_type = st.radio(
            "Test",
            ["Mann-Whitney U (2 groups)", "Kruskal-Wallis (3+ groups)", "Shapiro-Wilk (normality)"],
            horizontal=True,
        )

        groups = df[group_col].dropna().unique().tolist()
        if test_type == "Mann-Whitney U (2 groups)":
            g1_label = st.selectbox("Group A", groups, index=0)
            g2_label = st.selectbox("Group B", [g for g in groups if g != g1_label], index=0)
            alt = st.selectbox("Alternative", ["two-sided", "less", "greater"])

        if st.button("▶ Run Custom Test"):
            try:
                if test_type == "Mann-Whitney U (2 groups)":
                    g1 = df[df[group_col] == g1_label][target_col].dropna()
                    g2 = df[df[group_col] == g2_label][target_col].dropna()
                    stat, p_val = stats.mannwhitneyu(g1, g2, alternative=alt)
                    reject = p_val < alpha
                    st.metric("U Statistic", f"{stat:,.2f}")
                    st.metric("p-value", sig_level_badge(p_val))
                    st.markdown(f"**Result:** {result_badge(reject)}", unsafe_allow_html=True)
                    fig = px.box(
                        df[df[group_col].isin([g1_label, g2_label])],
                        x=group_col, y=target_col, color=group_col,
                        color_discrete_sequence=["#06B6D4", "#F43F5E"],
                        title=f"{target_col} by {group_col}",
                    )
                    st.plotly_chart(style_figure(fig), use_container_width=True)

                elif test_type == "Kruskal-Wallis (3+ groups)":
                    grps = [df[df[group_col] == g][target_col].dropna() for g in groups if len(df[df[group_col] == g][target_col].dropna()) > 1]
                    if len(grps) < 2:
                        st.warning("Need at least 2 valid groups.")
                    else:
                        stat, p_val = stats.kruskal(*grps)
                        reject = p_val < alpha
                        st.metric("H Statistic", f"{stat:.4f}")
                        st.metric("p-value", sig_level_badge(p_val))
                        st.markdown(f"**Result:** {result_badge(reject)}", unsafe_allow_html=True)
                        fig = px.box(df, x=group_col, y=target_col, color=group_col,
                                     color_discrete_sequence=PALETTE, title=f"{target_col} by {group_col}")
                        st.plotly_chart(style_figure(fig), use_container_width=True)

                elif test_type == "Shapiro-Wilk (normality)":
                    sample = df[target_col].dropna()
                    if len(sample) > 5000:
                        sample = sample.sample(5000, random_state=42)
                    stat, p_val = stats.shapiro(sample)
                    reject = p_val < alpha
                    st.metric("W Statistic", f"{stat:.4f}")
                    st.metric("p-value", sig_level_badge(p_val))
                    st.markdown(f"**Result:** {result_badge(reject)}", unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Test failed: {e}")
