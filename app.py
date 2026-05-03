import subprocess
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats
import numpy as np
from statsmodels.stats.weightstats import ztest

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
        .stApp { background-color: var(--bg-main); color: var(--text-primary); }
        .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
        section[data-testid="stSidebar"] {
            background-color: #0C1322;
            border-right: 1px solid var(--line-soft);
        }
        .stButton>button {
            border-radius: 12px;
            border: 1px solid rgba(124,58,237,0.45);
            background: linear-gradient(135deg,#7C3AED,#06B6D4);
            color: #F8FAFC; font-weight: 600; padding: 0.45rem 1rem;
            transition: all 0.2s ease-in-out;
            box-shadow: 0 8px 20px rgba(6,182,212,0.20);
        }
        .stButton>button:hover {
            filter: brightness(1.06);
            border: 1px solid rgba(6,182,212,0.8);
            transform: translateY(-1px);
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid var(--line-soft); border-radius: 12px;
            overflow: hidden; background-color: var(--bg-card);
            box-shadow: var(--shadow-strong);
        }
        .main-title {
            font-size: 2.35rem; font-weight: 800; line-height: 1.2;
            color: #F8FAFC; margin: 0.25rem 0 0.45rem 0;
            padding: 0.45rem 0.65rem;
            background: rgba(17,24,39,0.35); border-radius: 10px;
            display: inline-block;
        }
        .subtitle { color: var(--text-secondary); margin-bottom: 1rem; font-size: 1rem; }
        .kpi-card {
            border-radius: 16px; padding: 1rem 0.95rem; text-align: center;
            color: var(--text-primary); box-shadow: var(--shadow-strong);
            border: 1px solid rgba(255,255,255,0.05); margin-bottom: 0.4rem;
            background-color: var(--bg-card);
            transition: transform 0.18s ease, background-color 0.18s ease;
        }
        .kpi-card:hover { transform: translateY(-2px); background-color: var(--bg-card-hover); }
        .kpi-title { font-size: 0.92rem; opacity: 0.92; color: var(--text-secondary); }
        .kpi-value { font-size: 1.45rem; font-weight: 700; margin-top: 0.25rem; color: var(--text-primary); }
        .provider-badge {
            border-radius: 12px; padding: 0.8rem 1rem;
            text-align: center; font-weight: 600; margin-bottom: 0.7rem;
        }
        .good { background: rgba(16,185,129,0.18); border: 1px solid rgba(16,185,129,0.45); color: #bbf7d0; }
        .bad  { background: rgba(239,68,68,0.18);  border: 1px solid rgba(239,68,68,0.45);  color: #fecaca; }
        .hyp-box {
            background: rgba(124,58,237,0.08); border: 1px solid rgba(124,58,237,0.28);
            border-radius: 10px; padding: 1rem 1.2rem; margin-bottom: 1rem;
            color: var(--text-secondary); font-size: 0.94rem; line-height: 1.75;
        }
        .why-box {
            background: rgba(6,182,212,0.07); border: 1px solid rgba(6,182,212,0.22);
            border-radius: 10px; padding: 0.75rem 1.2rem; margin-bottom: 1rem;
            color: #67e8f9; font-size: 0.88rem; line-height: 1.7;
        }
        hr { border: none; height: 1px; background: var(--line-soft); margin: 1rem 0 1.2rem; }
        h1, h2, h3 { color: var(--text-primary); }
        p, label, .stCaption { color: var(--text-secondary); }
        </style>
        """,
        unsafe_allow_html=True,
    )


def resolve_path(*candidates):
    for c in candidates:
        p = BASE_DIR / c
        if p.exists():
            return p
    return None


def safe_run_script(script_name):
    script_path = BASE_DIR / script_name
    if not script_path.exists():
        st.error(f"`{script_name}` not found.")
        return False
    result = subprocess.run([sys.executable, str(script_path)], cwd=str(BASE_DIR), capture_output=True, text=True)
    if result.returncode == 0:
        st.success(f"{script_name} executed successfully.")
        if result.stdout.strip():
            with st.expander("Execution log"):
                st.code(result.stdout)
        return True
    st.error(f"{script_name} failed.")
    err = "\n".join(x for x in [result.stdout.strip(), result.stderr.strip()] if x)
    if err:
        with st.expander("Failure details"):
            st.code(err)
    return False


def display_images_from_folder(folder_path):
    if not folder_path.exists():
        st.info("No plots folder found yet.")
        return
    imgs = sorted([p for p in folder_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}])
    if not imgs:
        st.info("No images found.")
        return
    for img in imgs:
        st.image(str(img), caption=img.name, use_column_width=True)


def style_figure(fig):
    fig.update_layout(
        template="plotly_dark", font=dict(size=14), font_color="#E6EAF2",
        plot_bgcolor="#0F172A", paper_bgcolor="#070B14",
        margin=dict(l=20, r=20, t=60, b=20), showlegend=False, colorway=PALETTE,
    )
    fig.update_xaxes(showgrid=False, color="#9AA4B2")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(154,164,178,0.16)", color="#9AA4B2")
    return fig


def render_kpi_card(title, value, icon, bg_color):
    st.markdown(
        f'<div class="kpi-card" style="border-left:4px solid {bg_color};">'
        f'<div class="kpi-title">{icon} {title}</div>'
        f'<div class="kpi-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


def get_dashboard_df():
    p = resolve_path("data/final_provider_month_dataset.csv", "final_provider_month_dataset.csv")
    return pd.read_csv(p) if p else None


def get_cleaned_df():
    p = resolve_path(
        "data/final_review_dataset_cleaned.csv", "data/clean_reviews.csv",
        "data/final_review_dataset.csv", "final_review_dataset_cleaned.csv",
        "clean_reviews.csv", "final_review_dataset.csv",
    )
    return pd.read_csv(p) if p else None


def get_forecast_insights(provider_name):
    fp = BASE_DIR / f"{provider_name.lower()}_future_forecast.csv"
    if not fp.exists():
        return None
    fdf = pd.read_csv(fp)
    if fdf.empty or "yhat" not in fdf.columns:
        return None
    fdf["ds"] = pd.to_datetime(fdf["ds"], errors="coerce")
    fdf = fdf.dropna(subset=["ds", "yhat"]).sort_values("ds")
    if fdf.empty:
        return None
    tail = fdf.tail(7) if len(fdf) >= 7 else fdf.copy()
    change = float(tail["yhat"].iloc[-1]) - float(tail["yhat"].iloc[0])
    threshold = max(abs(float(tail["yhat"].iloc[0])) * 0.08, 0.05)
    if change > threshold:
        trend, message, level = "Increasing", "Churn is rising in the latest forecast window.", "error"
    elif change < -threshold:
        trend, message, level = "Decreasing", "Churn is improving with a downward forecast trend.", "success"
    else:
        trend, message, level = "Stable", "Churn is relatively stable over the recent forecast period.", "warning"
    peak_row = tail.loc[tail["yhat"].idxmax()]
    return {"trend": trend, "message": message, "level": level,
            "avg_predicted_churn": float(tail["yhat"].mean()),
            "peak_period": peak_row["ds"].strftime("%Y-%m-%d")}


def result_badge(reject):
    if reject:
        return '<span style="background:rgba(239,68,68,0.18);border:1px solid rgba(239,68,68,0.5);color:#fca5a5;padding:3px 12px;border-radius:8px;font-weight:600;">Reject H₀</span>'
    return '<span style="background:rgba(34,197,94,0.18);border:1px solid rgba(34,197,94,0.5);color:#bbf7d0;padding:3px 12px;border-radius:8px;font-weight:600;">Fail to Reject H₀</span>'


def sig_badge(p):
    if p < 0.001: return f"{p:.5f}  ⭐⭐⭐ very highly significant"
    if p < 0.01:  return f"{p:.4f}  ⭐⭐ highly significant"
    if p < 0.05:  return f"{p:.4f}  ⭐ significant"
    return f"{p:.4f}  (not significant)"


# ══════════════════════════════════════════════════════════════════════════════
apply_custom_css()

st.markdown('<div class="main-title">📊 Telecom Churn Analysis Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Interactive end-to-end UI — cleaning · EDA · modeling · forecasting · business insights · hypothesis testing</div>', unsafe_allow_html=True)
st.markdown("---")

section = st.sidebar.radio("Navigation", [
    "Data Cleaning", "EDA", "Model", "Forecasting", "Business Dashboard", "Hypothesis Testing"
])

# ══════════════════════════════════════════════════════════════════════════════
if section == "Data Cleaning":
    st.header("🧹 Data Cleaning")
    if not (BASE_DIR / "data_cleaning.py").exists():
        st.warning("`data_cleaning.py` is missing.")
    if st.button("Run Data Cleaning"):
        safe_run_script("data_cleaning.py")
    st.markdown("---")
    st.subheader("Cleaned Dataset Preview")
    cdf = get_cleaned_df()
    if cdf is None:
        st.info("No cleaned dataset found yet.")
    else:
        st.dataframe(cdf.head(10), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
elif section == "EDA":
    st.header("📈 Exploratory Data Analysis")
    if st.button("Run EDA"):
        safe_run_script("eda.py")
    st.markdown("---")
    st.subheader("🖼️ EDA Plots")
    display_images_from_folder(BASE_DIR / "plots")

# ══════════════════════════════════════════════════════════════════════════════
elif section == "Model":
    st.header("🤖 Machine Learning Models")
    if st.button("Run Models"):
        safe_run_script("model.py")
    st.markdown("---")
    sp = resolve_path("outputs/model_scores.csv", "model_scores.csv")
    if sp:
        st.subheader("📊 Model Scores")
        st.dataframe(pd.read_csv(sp), use_container_width=True)
    else:
        st.info("`model_scores.csv` not found yet.")
    st.markdown("---")
    st.subheader("🧠 Model Visualizations")
    c1, c2 = st.columns(2)
    i1 = BASE_DIR / "plots" / "model_accuracy_comparison.png"
    i2 = BASE_DIR / "plots" / "confusion_matrix.png"
    with c1:
        st.image(str(i1), caption="Model Accuracy Comparison", use_column_width=True) if i1.exists() else st.info("Not found.")
    with c2:
        st.image(str(i2), caption="Confusion Matrix", use_column_width=True) if i2.exists() else st.info("Not found.")

# ══════════════════════════════════════════════════════════════════════════════
elif section == "Forecasting":
    st.header("📈 Provider Forecasting")
    provider = st.selectbox("Select Provider", ["Airtel", "Jio", "Vi"])
    if st.button("Run Forecast"):
        with st.spinner("Running forecasting..."):
            try:
                from project import run_forecasting
            except ModuleNotFoundError as exc:
                st.error(f"Missing dependency: {exc.name}")
                st.stop()
            st.session_state["forecast_metrics"] = run_forecasting(provider)
        st.success(f"Forecast completed for {provider}.")
    if "forecast_metrics" in st.session_state:
        st.subheader("Forecast Metrics")
        st.json(st.session_state["forecast_metrics"])
    st.markdown("---")
    slug = provider.lower()
    c1, c2, c3 = st.columns(3)
    for col, fname, cap in [
        (c1, f"{slug}_trend.png", "Trend Plot"),
        (c2, f"{slug}_prophet_forecast.png", "Prophet Forecast"),
        (c3, f"{slug}_actual_vs_forecast.png", "Actual vs Forecast"),
    ]:
        p = BASE_DIR / fname
        with col:
            st.image(str(p), caption=cap, use_column_width=True) if p.exists() else st.info(f"{cap} not found.")
    st.markdown("---")
    ins = get_forecast_insights(provider)
    if ins is None:
        st.info("Run forecast first.")
    else:
        getattr(st, ins["level"])(ins["message"])
        i1, i2, i3 = st.columns(3)
        i1.metric("Trend Direction", ins["trend"])
        i2.metric("Avg Predicted Churn", f'{ins["avg_predicted_churn"]:.2f}')
        i3.metric("Peak Churn Period", ins["peak_period"])

# ══════════════════════════════════════════════════════════════════════════════
elif section == "Business Dashboard":
    st.header("📊 Business Dashboard")
    df = get_dashboard_df()
    if df is None:
        st.error("`final_provider_month_dataset.csv` not found.")
        st.stop()

    st.sidebar.subheader("Dashboard Filters")
    pv = sorted(df["provider"].dropna().unique().tolist())
    sp = st.sidebar.multiselect("Select Providers", pv, default=pv)
    fdf = df[df["provider"].isin(sp)].copy() if sp else df.copy()
    if fdf.empty:
        st.warning("No records for selected filters.")
        st.stop()

    st.subheader("⚡ KPI Overview")
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1: render_kpi_card("Total Reviews",       f'{int(fdf["total_reviews"].sum()):,}'           if "total_reviews"           in fdf else "N/A", "📊", "#06B6D4")
    with k2: render_kpi_card("Avg Rating",          f'{fdf["avg_rating"].mean():.2f}'               if "avg_rating"              in fdf else "N/A", "⭐", "#22C55E")
    with k3: render_kpi_card("Avg Sentiment",       f'{fdf["avg_sentiment"].mean():.3f}'            if "avg_sentiment"           in fdf else "N/A", "🙂", "#7C3AED")
    with k4: render_kpi_card("Strong Churn %",      f'{fdf["strong_churn_ratio"].mean()*100:.2f}%'  if "strong_churn_ratio"      in fdf else "N/A", "📉", "#F43F5E")
    with k5: render_kpi_card("Complaint Rate/100k", f'{fdf["complaint_rate_per_100k"].mean():.2f}'  if "complaint_rate_per_100k" in fdf else "N/A", "⚠️", "#F59E0B")

    st.markdown("---")
    if {"provider", "avg_rating", "strong_churn_ratio"}.issubset(fdf.columns):
        rank = fdf.copy()
        rank["score"] = rank["avg_rating"] - rank["strong_churn_ratio"] * 5
        b1, b2 = st.columns(2)
        with b1: st.markdown(f'<div class="provider-badge good">✅ Best: {rank.loc[rank["score"].idxmax(),"provider"]}</div>', unsafe_allow_html=True)
        with b2: st.markdown(f'<div class="provider-badge bad">⚠️ Needs Attention: {rank.loc[rank["score"].idxmin(),"provider"]}</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📌 Provider Comparison")
    c1, c2 = st.columns(2)
    with c1:
        if {"provider","avg_rating"}.issubset(fdf.columns):
            st.plotly_chart(style_figure(px.bar(fdf, x="provider", y="avg_rating", color="provider", color_discrete_sequence=PALETTE, title="Avg Rating by Provider")), use_container_width=True)
        if {"provider","strong_churn_ratio"}.issubset(fdf.columns):
            st.plotly_chart(style_figure(px.bar(fdf, x="provider", y="strong_churn_ratio", color="provider", color_discrete_sequence=PALETTE, title="Strong Churn Ratio")), use_container_width=True)
    with c2:
        if {"provider","avg_sentiment"}.issubset(fdf.columns):
            st.plotly_chart(style_figure(px.bar(fdf, x="provider", y="avg_sentiment", color="provider", color_discrete_sequence=PALETTE, title="Avg Sentiment by Provider")), use_container_width=True)
        if {"provider","complaint_rate_per_100k"}.issubset(fdf.columns):
            st.plotly_chart(style_figure(px.bar(fdf, x="provider", y="complaint_rate_per_100k", color="provider", color_discrete_sequence=PALETTE, title="Complaint Rate per 100k")), use_container_width=True)

    st.markdown("---")
    icols = [c for c in ["network_issue_ratio","billing_issue_ratio","support_issue_ratio","app_issue_ratio"] if c in fdf.columns]
    if icols:
        il = fdf.melt(id_vars=["provider"], value_vars=icols, var_name="Issue Type", value_name="Ratio")
        fig_i = px.bar(il, x="provider", y="Ratio", color="Issue Type", barmode="group", color_discrete_sequence=PALETTE, title="Issue Ratios by Provider")
        fig_i.update_layout(showlegend=True)
        st.plotly_chart(style_figure(fig_i), use_container_width=True)

    st.markdown("---")
    st.subheader("📄 Summary Table")
    st.dataframe(fdf.copy(), use_container_width=True)

    st.markdown("---")
    st.subheader("🧠 Dynamic Insights")
    ic1, ic2, ic3 = st.columns(3)
    if {"provider","strong_churn_ratio"}.issubset(fdf.columns):
        ic1.error(f"Highest Churn: **{fdf.loc[fdf['strong_churn_ratio'].idxmax(),'provider']}**")
    if {"provider","avg_rating"}.issubset(fdf.columns):
        ic2.warning(f"Lowest Rated: **{fdf.loc[fdf['avg_rating'].idxmin(),'provider']}**")
    if {"provider","complaint_rate_per_100k"}.issubset(fdf.columns):
        ic3.info(f"Highest Complaints: **{fdf.loc[fdf['complaint_rate_per_100k'].idxmax(),'provider']}**")

    st.markdown("---")
    thr = st.slider("Churn Risk Threshold (%)", 1, 100, 10)
    if {"provider","strong_churn_ratio"}.issubset(fdf.columns):
        rdf = fdf[["provider","strong_churn_ratio"]].copy()
        rdf["pct"] = rdf["strong_churn_ratio"] * 100
        rdf["risk_level"] = rdf["pct"].apply(lambda x: "High" if x >= thr else ("Medium" if x >= thr/2 else "Low"))
        st.dataframe(rdf, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
elif section == "Hypothesis Testing":
    st.header("🧪 Hypothesis Testing")
    st.markdown(
        '<div class="subtitle">Each test uses the statistically correct method chosen based on data type and research question — not forced to fit a fixed list.</div>',
        unsafe_allow_html=True,
    )

    df = get_cleaned_df()
    if df is None:
        st.error("Dataset not found. Run Data Cleaning first.")
        st.stop()

    alpha     = st.sidebar.slider("Significance Level (α)", 0.01, 0.10, 0.05, step=0.01)
    providers = sorted(df["provider"].dropna().unique().tolist())

    tabs = st.tabs([
        "H1 · Rating vs Churn",
        "H2 · Sentiment vs Churn",
        "H3 · Provider Ratings",
        "H4 · Reply Effect",
        "H5 · Issue Type vs Churn",
        "H6 · Word Count vs Churn",
    ])

    # ── H1: Rating vs Churn → Mann-Whitney U ──────────────────────────────────
    with tabs[0]:
        st.subheader("H1 · Do churned users give lower ratings?")
        st.markdown(
            '<div class="hyp-box">'
            '<b>H₀:</b> No significant difference in ratings between churned and non-churned users.<br>'
            '<b>H₁:</b> Churned users give significantly lower ratings.'
            '</div>'
            '<div class="why-box">'
            '🔍 <b>Test: Mann-Whitney U</b> — Rating is ordinal (1–5 stars), not continuous. '
            'Cannot assume normal distribution for discrete star ratings. '
            'Mann-Whitney U compares rank-order between 2 independent groups without needing normality — correct for ordinal data.'
            '</div>',
            unsafe_allow_html=True,
        )
        g1 = df[df["churn_intent_label"] == 1]["rating"].dropna()
        g0 = df[df["churn_intent_label"] == 0]["rating"].dropna()
        if len(g1) > 1 and len(g0) > 1:
            u_stat, p_val = stats.mannwhitneyu(g1, g0, alternative="less")
            reject = p_val < alpha
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("U Statistic",             f"{u_stat:,.0f}")
            c2.metric("p-value",                 sig_badge(p_val))
            c3.metric("Median (Churned)",        f"{g1.median():.1f}")
            c4.metric("Median (Not Churned)",    f"{g0.median():.1f}")
            st.markdown(f"**Decision:** {result_badge(reject)}", unsafe_allow_html=True)
            st.markdown("---")
            (st.success if reject else st.warning)(
                f"✅ Reject H₀ at α={alpha}. Churned users rate significantly lower (median={g1.median()}) than non-churned (median={g0.median()}). U={u_stat:,.0f}, p={p_val:.5f}."
                if reject else
                f"⚠️ Fail to reject H₀ at α={alpha}. No significant difference in ratings. p={p_val:.4f}."
            )
            lbl = df[df["churn_intent_label"].isin([0,1])]["churn_intent_label"].map({0:"Not Churned",1:"Churned"})
            fig = px.box(df[df["churn_intent_label"].isin([0,1])], x=lbl, y="rating", color=lbl,
                         color_discrete_sequence=["#22C55E","#F43F5E"], title="Rating — Churned vs Not Churned")
            st.plotly_chart(style_figure(fig), use_container_width=True)
        else:
            st.warning("Insufficient data.")

    # ── H2: Sentiment vs Churn → Z-Test ───────────────────────────────────────
    with tabs[1]:
        st.subheader("H2 · Do churned users have significantly lower sentiment scores?")
        st.markdown(
            '<div class="hyp-box">'
            '<b>H₀:</b> Mean sentiment score is the same for churned and non-churned users.<br>'
            '<b>H₁:</b> Churned users have significantly lower mean sentiment scores.'
            '</div>'
            '<div class="why-box">'
            '🔍 <b>Test: Two-Sample Z-Test</b> — Sentiment score is continuous (-1 to +1). '
            'Both groups have very large sample sizes (n &gt; 30), so by the Central Limit Theorem '
            'the sampling distribution of the mean is normal. Z-Test is the correct test for '
            'comparing two large-sample means.'
            '</div>',
            unsafe_allow_html=True,
        )
        s1 = df[df["churn_intent_label"] == 1]["sentiment_score"].dropna()
        s0 = df[df["churn_intent_label"] == 0]["sentiment_score"].dropna()
        if len(s1) > 30 and len(s0) > 30:
            z_stat, p_val = ztest(s1, s0, alternative="smaller")
            reject = p_val < alpha
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Z-Statistic",               f"{z_stat:.4f}")
            c2.metric("p-value",                   sig_badge(p_val))
            c3.metric("Mean Sentiment (Churned)",   f"{s1.mean():.4f}")
            c4.metric("Mean Sentiment (No Churn)",  f"{s0.mean():.4f}")
            st.markdown(f"**Decision:** {result_badge(reject)}", unsafe_allow_html=True)
            st.markdown("---")
            (st.success if reject else st.warning)(
                f"✅ Reject H₀ at α={alpha}. Z={z_stat:.4f}, p={p_val:.5f}. Churned users have significantly lower sentiment (mean={s1.mean():.4f}) vs non-churned (mean={s0.mean():.4f})."
                if reject else
                f"⚠️ Fail to reject H₀. Sentiment means not significantly different. p={p_val:.4f}."
            )
            st.info(f"Sample sizes — Churned: n={len(s1)}, Not Churned: n={len(s0)} (both > 30 ✅ Z-Test valid)")
            pdf = pd.DataFrame({
                "Sentiment Score": pd.concat([s1, s0]).values,
                "Group": ["Churned"]*len(s1) + ["Not Churned"]*len(s0),
            })
            fig = px.histogram(pdf, x="Sentiment Score", color="Group", barmode="overlay",
                               color_discrete_sequence=["#F43F5E","#06B6D4"],
                               title="Sentiment Score — Z-Test Groups", opacity=0.75, nbins=30)
            st.plotly_chart(style_figure(fig), use_container_width=True)
        else:
            st.warning(f"Z-Test requires n > 30 for both groups. Churned: n={len(s1)}, Not Churned: n={len(s0)}.")

    # ── H3: Provider Ratings → Kruskal-Wallis ─────────────────────────────────
    with tabs[2]:
        st.subheader("H3 · Do ratings differ significantly across providers?")
        st.markdown(
            '<div class="hyp-box">'
            '<b>H₀:</b> All providers receive similar rating distributions.<br>'
            '<b>H₁:</b> At least one provider receives significantly different ratings.'
            '</div>'
            '<div class="why-box">'
            '🔍 <b>Test: Kruskal-Wallis H Test</b> — Comparing ratings across 3+ providers. '
            'Rating is ordinal and not normally distributed (discrete 1–5 values). '
            'One-Way ANOVA requires normality which does not hold here. '
            'Kruskal-Wallis is the correct non-parametric alternative for 3+ independent groups.'
            '</div>',
            unsafe_allow_html=True,
        )
        pgroups  = [df[df["provider"]==p]["rating"].dropna() for p in providers]
        pgroups  = [g for g in pgroups if len(g) > 1]
        valid_p  = [p for p in providers if len(df[df["provider"]==p]["rating"].dropna()) > 1]
        if len(pgroups) >= 2:
            h_stat, p_val = stats.kruskal(*pgroups)
            reject = p_val < alpha
            c1,c2 = st.columns(2)
            c1.metric("H Statistic", f"{h_stat:.4f}")
            c2.metric("p-value",     sig_badge(p_val))
            st.markdown(f"**Decision:** {result_badge(reject)}", unsafe_allow_html=True)
            st.markdown("---")
            (st.success if reject else st.warning)(
                f"✅ Reject H₀ at α={alpha}. H={h_stat:.4f}, p={p_val:.5f}. Ratings differ significantly across providers."
                if reject else
                f"⚠️ Fail to reject H₀. No significant difference in ratings across providers. p={p_val:.4f}."
            )
            fig = px.box(df, x="provider", y="rating", color="provider",
                         color_discrete_sequence=PALETTE, title="Rating by Provider — Kruskal-Wallis Groups")
            st.plotly_chart(style_figure(fig), use_container_width=True)
            st.dataframe(pd.DataFrame([{
                "Provider": p, "Count": len(df[df["provider"]==p]["rating"].dropna()),
                "Median": df[df["provider"]==p]["rating"].median(),
                "Mean": round(df[df["provider"]==p]["rating"].mean(), 3),
            } for p in valid_p]), use_container_width=True)
            if reject and len(valid_p) >= 2:
                st.markdown("#### Post-Hoc Pairwise Mann-Whitney U")
                st.caption("Kruskal-Wallis only tells us 'at least one group differs'. Pairwise tests reveal which specific pairs.")
                rows = []
                for i in range(len(valid_p)):
                    for j in range(i+1, len(valid_p)):
                        g1 = df[df["provider"]==valid_p[i]]["rating"].dropna()
                        g2 = df[df["provider"]==valid_p[j]]["rating"].dropna()
                        u, p = stats.mannwhitneyu(g1, g2, alternative="two-sided")
                        rows.append({"Provider A": valid_p[i], "Provider B": valid_p[j],
                                     "U Stat": round(u,2), "p-value": round(p,5),
                                     "Significant?": "✅ Yes" if p < alpha else "❌ No"})
                st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.warning("Need at least 2 providers with data.")

    # ── H4: Reply Effect → Mann-Whitney U ─────────────────────────────────────
    with tabs[3]:
        st.subheader("H4 · Does receiving a reply lead to higher ratings?")
        st.markdown(
            '<div class="hyp-box">'
            '<b>H₀:</b> Reviews with and without a reply have the same rating distribution.<br>'
            '<b>H₁:</b> Reviews that received a reply have significantly higher ratings.'
            '</div>'
            '<div class="why-box">'
            '🔍 <b>Test: Mann-Whitney U</b> — Same reasoning as H1. Rating is ordinal, '
            'two independent groups (replied / not replied), normality cannot be assumed. '
            'Mann-Whitney U is the appropriate non-parametric test.'
            '</div>',
            unsafe_allow_html=True,
        )
        r1 = df[df["has_reply"]==1]["rating"].dropna()
        r0 = df[df["has_reply"]==0]["rating"].dropna()
        if len(r1) > 1 and len(r0) > 1:
            u_stat, p_val = stats.mannwhitneyu(r1, r0, alternative="greater")
            reject = p_val < alpha
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("U Statistic",       f"{u_stat:,.0f}")
            c2.metric("p-value",           sig_badge(p_val))
            c3.metric("Median (Replied)",  f"{r1.median():.1f}")
            c4.metric("Median (No Reply)", f"{r0.median():.1f}")
            st.markdown(f"**Decision:** {result_badge(reject)}", unsafe_allow_html=True)
            st.markdown("---")
            (st.success if reject else st.warning)(
                f"✅ Reject H₀ at α={alpha}. Reviews with replies are rated significantly higher. U={u_stat:,.0f}, p={p_val:.5f}."
                if reject else
                f"⚠️ Fail to reject H₀. No significant rating uplift from replies. p={p_val:.4f}."
            )
            pdf = pd.DataFrame({
                "Group":  ["Has Reply"]*len(r1) + ["No Reply"]*len(r0),
                "Rating": pd.concat([r1, r0]).values,
            })
            fig = px.histogram(pdf, x="Rating", color="Group", barmode="overlay",
                               color_discrete_sequence=["#22C55E","#F43F5E"],
                               title="Rating — Reply vs No Reply", opacity=0.75)
            st.plotly_chart(style_figure(fig), use_container_width=True)
        else:
            st.warning("Insufficient data.")

    # ── H5: Issue Type vs Churn → Chi-Square ──────────────────────────────────
    with tabs[4]:
        st.subheader("H5 · Are specific issue types associated with churn intent?")
        st.markdown(
            '<div class="hyp-box">'
            '<b>H₀:</b> Issue type is independent of churn intent.<br>'
            '<b>H₁:</b> There is a significant association between issue type and churn intent.'
            '</div>'
            '<div class="why-box">'
            '🔍 <b>Test: Chi-Square Test of Independence (χ²)</b> — Both variables are categorical: '
            'issue flag (0/1) and churn label (0/1). Chi-Square is the only appropriate test '
            'for independence between two categorical variables. T/Z/Kruskal tests cannot be used here.'
            '</div>',
            unsafe_allow_html=True,
        )
        issue_map = [
            ("Network Issue", "contains_network_issue"),
            ("Billing Issue", "contains_billing_issue"),
            ("Support Issue", "contains_support_issue"),
            ("App Bug",       "contains_app_bug_issue"),
            ("Pricing Issue", "contains_pricing_issue"),
        ]
        vdf = df[df["churn_intent_label"].isin([0,1])].copy()
        rows, ctables = [], {}
        for label, col in issue_map:
            if col not in vdf.columns:
                continue
            ct = pd.crosstab(vdf[col], vdf["churn_intent_label"])
            ct.index = ["No Issue", "Has Issue"]
            ct.columns = ["Not Churned", "Churned"]
            ctables[label] = ct
            if ct.shape == (2,2):
                chi2, p, dof, _ = stats.chi2_contingency(ct)
                cw  = vdf[vdf[col]==1]["churn_intent_label"].mean()*100
                cwn = vdf[vdf[col]==0]["churn_intent_label"].mean()*100
                rows.append({
                    "Issue Type":            label,
                    "χ² Statistic":          round(chi2,4),
                    "df":                    dof,
                    "p-value":               round(p,5),
                    "Significant?":          "✅ Yes" if p < alpha else "❌ No",
                    "Churn % WITH Issue":    f"{cw:.1f}%",
                    "Churn % WITHOUT Issue": f"{cwn:.1f}%",
                })
        if rows:
            rdf = pd.DataFrame(rows).sort_values("χ² Statistic", ascending=False)
            st.dataframe(rdf, use_container_width=True)
            sig = rdf[rdf["Significant?"]=="✅ Yes"]["Issue Type"].tolist()
            (st.success if sig else st.warning)(
                f"✅ Significant associations: **{', '.join(sig)}**" if sig
                else "No issue types significantly associated with churn at this α level."
            )
            cr = [{"Issue": r["Issue Type"], "Churn Rate (%)": float(r["Churn % WITH Issue"].replace("%",""))} for r in rows]
            fig = px.bar(pd.DataFrame(cr), x="Issue", y="Churn Rate (%)", color="Issue",
                         color_discrete_sequence=PALETTE,
                         title="Churn Rate (%) Among Users Reporting Each Issue", text="Churn Rate (%)")
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            st.plotly_chart(style_figure(fig), use_container_width=True)
            sel = st.selectbox("View contingency table for:", list(ctables.keys()))
            st.dataframe(ctables[sel], use_container_width=True)
            st.caption("Rows = issue present or not. Columns = churn label. Chi-Square checks if this pattern could occur by chance.")
        else:
            st.warning("Issue columns not found in dataset.")

    # ── H6: Word Count vs Churn → Independent T-Test ─────────────────────────
    with tabs[5]:
        st.subheader("H6 · Do churned users write longer reviews?")
        st.markdown(
            '<div class="hyp-box">'
            '<b>H₀:</b> Mean word count is the same for churned and non-churned users.<br>'
            '<b>H₁:</b> Churned users write significantly longer reviews.'
            '</div>'
            '<div class="why-box">'
            '🔍 <b>Test: Independent Samples T-Test (Welch\'s)</b> — Word count is a continuous '
            'numeric variable. Comparing means of two independent groups. With large samples, '
            'T-Test is robust to non-normality via CLT. Welch\'s version (equal_var=False) '
            'is used because the two groups likely have different variances — safer than assuming equality.'
            '</div>',
            unsafe_allow_html=True,
        )
        w1 = df[df["churn_intent_label"]==1]["word_count"].dropna()
        w0 = df[df["churn_intent_label"]==0]["word_count"].dropna()
        if len(w1) > 1 and len(w0) > 1:
            t_stat, p_val = stats.ttest_ind(w1, w0, equal_var=False, alternative="greater")
            reject = p_val < alpha
            c1,c2,c3,c4 = st.columns(4)
            c1.metric("T-Statistic",               f"{t_stat:.4f}")
            c2.metric("p-value",                   sig_badge(p_val))
            c3.metric("Mean Words (Churned)",       f"{w1.mean():.1f}")
            c4.metric("Mean Words (Not Churned)",   f"{w0.mean():.1f}")
            st.markdown(f"**Decision:** {result_badge(reject)}", unsafe_allow_html=True)
            st.markdown("---")
            (st.success if reject else st.warning)(
                f"✅ Reject H₀ at α={alpha}. Churned users write significantly longer reviews (mean={w1.mean():.1f} words) vs non-churned (mean={w0.mean():.1f} words). t={t_stat:.4f}, p={p_val:.5f}."
                if reject else
                f"⚠️ Fail to reject H₀. No significant difference in review length. p={p_val:.4f}."
            )
            pdf = pd.DataFrame({
                "Word Count": pd.concat([w1, w0]).values,
                "Group": ["Churned"]*len(w1) + ["Not Churned"]*len(w0),
            })
            fig = px.box(pdf, x="Group", y="Word Count", color="Group",
                         color_discrete_sequence=["#F43F5E","#22C55E"],
                         title="Word Count — Churned vs Not Churned (T-Test)")
            st.plotly_chart(style_figure(fig), use_container_width=True)
            st.dataframe(pd.DataFrame({
                "Group":   ["Churned",       "Not Churned"],
                "Count":   [len(w1),          len(w0)],
                "Mean":    [round(w1.mean(),2), round(w0.mean(),2)],
                "Std Dev": [round(w1.std(),2),  round(w0.std(),2)],
                "Median":  [w1.median(),       w0.median()],
            }), use_container_width=True)
        else:
            st.warning("Insufficient data.")