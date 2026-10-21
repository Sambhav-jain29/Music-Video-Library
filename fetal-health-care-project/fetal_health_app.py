import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time
import os

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="FetalCare Monitor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: linear-gradient(135deg, #0f1923 0%, #1a2a3a 50%, #0f1923 100%); }
.main-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.8rem;
    background: linear-gradient(90deg, #7fffff, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center; margin-bottom: 0.2rem;
}
.subtitle { color:#94a3b8; text-align:center; font-size:1rem; font-weight:300; margin-bottom:2rem; }
.metric-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px; padding: 1.2rem 1.5rem;
}
.metric-label { color:#64748b; font-size:0.78rem; text-transform:uppercase; letter-spacing:0.1em; font-weight:500; }
.metric-value { font-size:2rem; font-weight:600; color:#e2e8f0; line-height:1.1; }
.metric-unit  { font-size:0.9rem; color:#94a3b8; font-weight:300; }
.badge-normal  { background:#064e3b; color:#34d399; border:1px solid #34d399; border-radius:999px; padding:3px 14px; font-size:0.82rem; }
.badge-suspect { background:#78350f; color:#fbbf24; border:1px solid #fbbf24; border-radius:999px; padding:3px 14px; font-size:0.82rem; }
.badge-patho   { background:#7f1d1d; color:#f87171; border:1px solid #f87171; border-radius:999px; padding:3px 14px; font-size:0.82rem; }
[data-testid="stSidebar"] { background:rgba(15,25,35,0.95); border-right:1px solid rgba(255,255,255,0.06); }
.section-header {
    font-family:'DM Serif Display',serif; color:#cbd5e1; font-size:1.3rem;
    border-bottom:1px solid rgba(255,255,255,0.07); padding-bottom:0.4rem; margin:1.5rem 0 1rem 0;
}
.stTabs [data-baseweb="tab-list"] { gap:8px; background:rgba(255,255,255,0.03); border-radius:12px; padding:4px; }
.stTabs [data-baseweb="tab"]      { background:transparent; border-radius:9px; color:#94a3b8; font-size:0.9rem; }
.stTabs [aria-selected="true"]    { background:rgba(167,139,250,0.2)!important; color:#a78bfa!important; }
hr { border-color:rgba(255,255,255,0.06); }
.stButton>button {
    background:linear-gradient(135deg,#7c3aed,#2563eb); color:white; border:none;
    border-radius:10px; font-weight:500; padding:0.5rem 1.5rem; transition:opacity 0.2s;
}
.stButton>button:hover { opacity:0.85; }
.stAlert { border-radius:12px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  LOAD DATA & TRAIN RANDOM FOREST
# ─────────────────────────────────────────────
FEATURE_COLS = [
    "baseline value", "accelerations", "fetal_movement", "uterine_contractions",
    "light_decelerations", "severe_decelerations", "prolongued_decelerations",
    "abnormal_short_term_variability", "mean_value_of_short_term_variability",
    "percentage_of_time_with_abnormal_long_term_variability",
    "mean_value_of_long_term_variability",
    "histogram_width", "histogram_min", "histogram_max",
    "histogram_number_of_peaks", "histogram_number_of_zeroes",
    "histogram_mode", "histogram_mean", "histogram_median",
    "histogram_variance", "histogram_tendency",
]

@st.cache_resource
def load_and_train():
    for path in ["fetal_health.csv", "/mnt/user-data/uploads/fetal_health.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            break
    else:
        st.error("fetal_health.csv not found. Place it alongside this script.")
        st.stop()

    X = df[FEATURE_COLS]
    y = df["fetal_health"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    clf = RandomForestClassifier(n_estimators=200, max_depth=None,
                                  random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    return clf, acc, importances, df

clf, model_acc, feat_imp, raw_df = load_and_train()

LABEL_MAP = {1: "Normal", 2: "Suspect", 3: "Pathological"}
BADGE_MAP = {1: "badge-normal",  2: "badge-suspect",  3: "badge-patho"}
COLOR_MAP = {1: "#34d399",       2: "#fbbf24",        3: "#f87171"}


# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────
def simulate_ctg(baseline, variability, duration=20):
    t     = np.linspace(0, duration, duration * 4)
    noise = np.random.normal(0, max(variability / 3, 0.5), len(t))
    wave  = 3 * np.sin(2 * np.pi * t / 5) + 2 * np.sin(2 * np.pi * t / 2.5)
    fhr   = np.clip(baseline + wave + noise, 50, 210)
    uc    = np.abs(np.sin(2 * np.pi * t / 8)) * 60 + np.random.normal(0, 3, len(t))
    return t, fhr, uc

def gauge_chart(value, title, min_v, max_v, normal_low, normal_high, unit=""):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        title={"text": f"<b>{title}</b><br><span style='font-size:0.8em;color:#94a3b8'>{unit}</span>",
               "font": {"color": "#cbd5e1", "size": 13}},
        number={"font": {"color": "#e2e8f0", "size": 26}, "suffix": f" {unit}"},
        gauge={
            "axis": {"range": [min_v, max_v], "tickcolor": "#475569",
                     "tickfont": {"color": "#64748b", "size": 10}},
            "bar":  {"color": "#7c3aed", "thickness": 0.25},
            "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
            "steps": [
                {"range": [min_v, normal_low],      "color": "rgba(248,113,113,0.15)"},
                {"range": [normal_low, normal_high], "color": "rgba(52,211,153,0.15)"},
                {"range": [normal_high, max_v],      "color": "rgba(248,113,113,0.15)"},
            ],
            "threshold": {"line": {"color": "#f472b6", "width": 2},
                          "thickness": 0.8, "value": value},
        },
    ))
    fig.update_layout(height=200, margin=dict(t=40, b=10, l=20, r=20),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font={"family": "DM Sans"})
    return fig


# ─────────────────────────────────────────────
#  SIDEBAR – INPUTS  (no gravida / parity)
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🫀 FetalCare Monitor")
    st.markdown(
        f"<small style='color:#64748b'>RF Model · Accuracy: "
        f"<b style='color:#a78bfa'>{model_acc*100:.1f}%</b></small>",
        unsafe_allow_html=True,
    )
    st.markdown("---")

    st.markdown("### 👩 Patient Details")
    patient_name = st.text_input("Patient Name", "Jane Doe")
    age          = st.number_input("Maternal Age (years)", 18, 50, 28)
    ga_weeks     = st.number_input("Gestational Age (weeks)", 20, 42, 36)
    ga_days      = st.slider("+ Days", 0, 6, 3)

    st.markdown("---")
    st.markdown("### 📡 CTG Core Parameters")
    baseline_value       = st.slider("Baseline FHR Value (bpm)", 80, 200, 133)
    accelerations        = st.number_input("Accelerations (/sec)",          0.000, 0.020, 0.003, 0.001, format="%.3f")
    fetal_movement       = st.number_input("Fetal Movement (/sec)",         0.000, 0.600, 0.000, 0.001, format="%.3f")
    uterine_contractions = st.number_input("Uterine Contractions (/sec)",   0.000, 0.020, 0.008, 0.001, format="%.3f")

    st.markdown("---")
    st.markdown("### 📉 Decelerations")
    light_decelerations      = st.number_input("Light Decelerations (/sec)",    0.000, 0.020, 0.003, 0.001, format="%.3f")
    severe_decelerations     = st.number_input("Severe Decelerations (/sec)",   0.000, 0.010, 0.000, 0.001, format="%.3f")
    prolongued_decelerations = st.number_input("Prolonged Decelerations (/sec)",0.000, 0.010, 0.000, 0.001, format="%.3f")

    st.markdown("---")
    st.markdown("### 〰️ Variability")
    abnormal_stv     = st.slider("Abnormal Short-term Variability (%)", 0, 100, 20)
    mean_stv         = st.number_input("Mean STV (bpm)",         0.0, 20.0,  2.0, 0.1, format="%.1f")
    pct_abnormal_ltv = st.slider("% Time Abnormal LTV",          0, 100,  0)
    mean_ltv         = st.number_input("Mean LTV (bpm)",         0.0, 60.0, 10.0, 0.5, format="%.1f")

    st.markdown("---")
    st.markdown("### 📊 FHR Histogram")
    hist_width    = st.slider("Histogram Width",           0,  200, 130)
    hist_min      = st.slider("Histogram Min (bpm)",      50,  160,  68)
    hist_max      = st.slider("Histogram Max (bpm)",     100,  250, 198)
    hist_peaks    = st.slider("Number of Peaks",           0,   20,   6)
    hist_zeroes   = st.slider("Number of Zeroes",          0,   10,   1)
    hist_mode     = st.slider("Histogram Mode (bpm)",     50,  200, 141)
    hist_mean     = st.slider("Histogram Mean (bpm)",     50,  200, 136)
    hist_median   = st.slider("Histogram Median (bpm)",   50,  200, 140)
    hist_variance = st.slider("Histogram Variance",        0,  300,  12)
    hist_tendency = st.selectbox(
        "Histogram Tendency", [-1, 0, 1], index=1,
        format_func=lambda x: {-1: "Left (−1)", 0: "Symmetric (0)", 1: "Right (+1)"}[x],
    )


# ─────────────────────────────────────────────
#  PREDICT
# ─────────────────────────────────────────────
input_vec = np.array([[
    baseline_value, accelerations, fetal_movement, uterine_contractions,
    light_decelerations, severe_decelerations, prolongued_decelerations,
    abnormal_stv, mean_stv, pct_abnormal_ltv, mean_ltv,
    hist_width, hist_min, hist_max, hist_peaks, hist_zeroes,
    hist_mode, hist_mean, hist_median, hist_variance, hist_tendency,
]])

pred_class  = int(clf.predict(input_vec)[0])
pred_proba  = clf.predict_proba(input_vec)[0]
status      = LABEL_MAP[pred_class]
badge_cls   = BADGE_MAP[pred_class]
status_color= COLOR_MAP[pred_class]
proba_dict  = {cls: round(p * 100, 1) for cls, p in zip(clf.classes_, pred_proba)}

t, fhr_signal, uc_signal = simulate_ctg(baseline_value, mean_stv)


# ─────────────────────────────────────────────
#  HEADER BANNER
# ─────────────────────────────────────────────
st.markdown('<p class="main-title">FetalCare Monitor</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Random Forest Classifier · Cardiotocography Analysis · 21-Feature Dataset</p>',
    unsafe_allow_html=True,
)

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Patient</div>'
                f'<div class="metric-value" style="font-size:1.3rem">{patient_name}</div></div>',
                unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card"><div class="metric-label">Gest. Age</div>'
                f'<div class="metric-value">{ga_weeks}<span class="metric-unit">+{ga_days}w</span></div></div>',
                unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-card"><div class="metric-label">FHR Baseline</div>'
                f'<div class="metric-value">{baseline_value}<span class="metric-unit">bpm</span></div></div>',
                unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="metric-card"><div class="metric-label">RF Confidence</div>'
                f'<div class="metric-value">{proba_dict[pred_class]}<span class="metric-unit">%</span></div></div>',
                unsafe_allow_html=True)
with c5:
    st.markdown(f'<div class="metric-card"><div class="metric-label">RF Prediction</div>'
                f'<div class="metric-value" style="font-size:1.3rem">'
                f'<span class="{badge_cls}">{status}</span></div></div>',
                unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈  CTG Trace", "🎯  Gauges", "🌲  RF Analysis",
    "🔮  Risk Radar", "📋  Report",
])


# ══════════════════════════════════════════════
#  TAB 1 – CTG TRACE
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<p class="section-header">Cardiotocography Trace (Simulated from Inputs)</p>',
                unsafe_allow_html=True)

    fig_ctg = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.65, 0.35], vertical_spacing=0.06,
        subplot_titles=["Fetal Heart Rate (bpm)", "Uterine Contractions (mmHg)"],
    )
    fig_ctg.add_trace(go.Scatter(x=t, y=fhr_signal, mode="lines",
                                  line=dict(color="#7fffff", width=1.5),
                                  fill="tozeroy", fillcolor="rgba(127,255,255,0.05)"), row=1, col=1)
    fig_ctg.add_hrect(y0=110, y1=160, line_width=0, fillcolor="rgba(52,211,153,0.06)", row=1, col=1)
    fig_ctg.add_hline(y=110, line_dash="dot", line_color="rgba(52,211,153,0.30)",
                      line_width=1, row=1, col=1)
    fig_ctg.add_hline(y=160, line_dash="dot", line_color="rgba(52,211,153,0.30)",
                      line_width=1, row=1, col=1)
    fig_ctg.add_hline(y=baseline_value, line_dash="dash", line_color="#f472b6",
                      line_width=1.5, row=1, col=1,
                      annotation_text=f"Baseline {baseline_value} bpm",
                      annotation_font_color="#f472b6", annotation_position="right")
    fig_ctg.add_trace(go.Scatter(x=t, y=uc_signal, mode="lines",
                                  line=dict(color="#a78bfa", width=1.5),
                                  fill="tozeroy", fillcolor="rgba(167,139,250,0.08)"), row=2, col=1)

    fig_ctg.update_layout(height=450, showlegend=False,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(family="DM Sans", color="#94a3b8"),
                          margin=dict(l=60, r=20, t=50, b=40))
    for ax in [fig_ctg.layout.xaxis, fig_ctg.layout.xaxis2]:
        ax.gridcolor = "rgba(255,255,255,0.04)"; ax.zeroline = False
    for ax in [fig_ctg.layout.yaxis, fig_ctg.layout.yaxis2]:
        ax.gridcolor = "rgba(255,255,255,0.06)"; ax.zeroline = False
    for ann in fig_ctg.layout.annotations:
        ann.font.color = "#64748b"
    fig_ctg.layout.yaxis.range  = [60, 200]
    fig_ctg.layout.yaxis2.range = [0, 100]
    st.plotly_chart(fig_ctg, use_container_width=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Min FHR",      f"{fhr_signal.min():.0f} bpm")
    m2.metric("Max FHR",      f"{fhr_signal.max():.0f} bpm")
    m3.metric("Mean FHR",     f"{fhr_signal.mean():.1f} bpm")
    m4.metric("Variability σ", f"{fhr_signal.std():.1f} bpm")

    st.markdown('<p class="section-header">Deceleration Pattern</p>', unsafe_allow_html=True)
    dec_labels = ["Light Decelerations", "Severe Decelerations", "Prolonged Decelerations"]
    dec_vals   = [light_decelerations, severe_decelerations, prolongued_decelerations]
    fig_dec = go.Figure(go.Bar(
        x=dec_labels, y=dec_vals,
        marker_color=["#fbbf24", "#f87171", "#dc2626"], marker_line_width=0,
        text=[f"{v:.4f}" for v in dec_vals], textposition="outside",
        textfont=dict(color="#e2e8f0", size=12),
    ))
    fig_dec.update_layout(height=220, showlegend=False,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(family="DM Sans", color="#94a3b8"),
                          yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zeroline=False),
                          xaxis=dict(gridcolor="rgba(0,0,0,0)"),
                          margin=dict(l=20, r=20, t=10, b=30))
    st.plotly_chart(fig_dec, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 2 – GAUGES
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-header">Real-time Parameter Gauges</p>', unsafe_allow_html=True)

    g1, g2, g3 = st.columns(3)
    with g1: st.plotly_chart(gauge_chart(baseline_value, "FHR Baseline",       50, 210,  110, 160, "bpm"), use_container_width=True)
    with g2: st.plotly_chart(gauge_chart(mean_stv,       "Mean STV",            0,  20,  0.5,   7, "bpm"), use_container_width=True)
    with g3: st.plotly_chart(gauge_chart(mean_ltv,       "Mean LTV",            0,  60,    0,  30, "bpm"), use_container_width=True)

    g4, g5, g6 = st.columns(3)
    with g4: st.plotly_chart(gauge_chart(abnormal_stv,     "Abnormal STV",      0, 100,    0,  30, "%"),   use_container_width=True)
    with g5: st.plotly_chart(gauge_chart(pct_abnormal_ltv, "Abnormal LTV Time", 0, 100,    0,  20, "%"),   use_container_width=True)
    with g6: st.plotly_chart(gauge_chart(hist_variance,    "Histogram Variance", 0, 300,   0,  50, ""),    use_container_width=True)

    st.markdown('<p class="section-header">RF Class Probabilities</p>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    for col, (cls, label, color) in zip(
        [p1, p2, p3],
        [(1, "Normal", "#34d399"), (2, "Suspect", "#fbbf24"), (3, "Pathological", "#f87171")],
    ):
        p = proba_dict.get(cls, 0)
        fig_p = go.Figure(go.Indicator(
            mode="gauge+number", value=p,
            title={"text": f"<b>{label}</b>", "font": {"color": color, "size": 13}},
            number={"font": {"color": "#e2e8f0", "size": 26}, "suffix": "%"},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#475569",
                         "tickfont": {"color": "#64748b", "size": 10}},
                "bar":  {"color": color, "thickness": 0.3},
                "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                "steps": [{"range": [0, 100], "color": "rgba(255,255,255,0.03)"}],
            },
        ))
        fig_p.update_layout(height=180, margin=dict(t=40, b=5, l=20, r=20),
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font={"family": "DM Sans"})
        col.plotly_chart(fig_p, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 3 – RF ANALYSIS
# ══════════════════════════════════════════════
with tab3:
    col_fi, col_dist = st.columns([3, 2], gap="large")

    with col_fi:
        st.markdown('<p class="section-header">Feature Importances (Random Forest)</p>', unsafe_allow_html=True)
        top_fi = feat_imp.head(15)
        bar_colors = ["#a78bfa" if i < 3 else "#7fffff" if i < 7 else "#64748b"
                      for i in range(len(top_fi))]
        fig_fi = go.Figure(go.Bar(
            x=top_fi.values[::-1],
            y=top_fi.index[::-1],
            orientation="h",
            marker_color=bar_colors[::-1],
            marker_line_width=0,
            text=[f"{v:.3f}" for v in top_fi.values[::-1]],
            textposition="outside",
            textfont=dict(color="#e2e8f0", size=10),
        ))
        fig_fi.update_layout(
            height=430, showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans", color="#94a3b8"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zeroline=False, title="Importance"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", zeroline=False),
            margin=dict(l=250, r=60, t=20, b=40),
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    with col_dist:
        st.markdown('<p class="section-header">Dataset Class Distribution</p>', unsafe_allow_html=True)
        class_counts = raw_df["fetal_health"].value_counts().sort_index()
        fig_pie = go.Figure(go.Pie(
            labels=["Normal (1)", "Suspect (2)", "Pathological (3)"],
            values=class_counts.values,
            marker_colors=["#34d399", "#fbbf24", "#f87171"],
            hole=0.55,
            textfont=dict(color="#e2e8f0", size=12),
            hovertemplate="%{label}: %{value} samples (%{percent})<extra></extra>",
        ))
        fig_pie.update_layout(
            height=240, showlegend=True,
            legend=dict(font=dict(color="#94a3b8", size=11), bgcolor="rgba(0,0,0,0)"),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="DM Sans"), margin=dict(l=10, r=10, t=10, b=10),
            annotations=[dict(text=f"{len(raw_df)}<br>samples", x=0.5, y=0.5,
                              font_size=13, font_color="#94a3b8", showarrow=False)],
        )
        st.plotly_chart(fig_pie, use_container_width=True)

        st.markdown('<p class="section-header" style="font-size:1rem">Model Info</p>', unsafe_allow_html=True)
        rows_html = "".join([
            f'<div style="display:flex;justify-content:space-between;padding:0.3rem 0;'
            f'border-bottom:1px solid rgba(255,255,255,0.05)">'
            f'<span style="color:#64748b;font-size:0.85rem">{k}</span>'
            f'<span style="color:{vc};font-size:0.85rem;font-weight:600">{v}</span></div>'
            for k, v, vc in [
                ("Algorithm",        "Random Forest",         "#a78bfa"),
                ("Estimators",       "200 trees",             "#e2e8f0"),
                ("Test Accuracy",    f"{model_acc*100:.2f}%", "#34d399"),
                ("Features",         "21",                    "#e2e8f0"),
                ("Train/Test Split", "80 / 20",               "#e2e8f0"),
                ("Total Samples",    str(len(raw_df)),         "#e2e8f0"),
            ]
        ])
        st.markdown(
            f'<div style="background:rgba(255,255,255,0.04);border-radius:12px;'
            f'padding:1rem 1.2rem">{rows_html}</div>',
            unsafe_allow_html=True,
        )

    # Histogram profile
    st.markdown('<p class="section-header">FHR Histogram Profile (from Inputs)</p>', unsafe_allow_html=True)
    x_hist = np.linspace(hist_min, hist_max, 300)
    mu, sigma = hist_mean, max(np.sqrt(hist_variance), 1)
    y_hist = np.exp(-0.5 * ((x_hist - mu) / sigma) ** 2)
    if hist_tendency == 1:
        y_hist *= np.linspace(0.6, 1.0, 300)
    elif hist_tendency == -1:
        y_hist *= np.linspace(1.0, 0.6, 300)

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(x=x_hist, y=y_hist, mode="lines",
                                   line=dict(color="#7fffff", width=2),
                                   fill="tozeroy", fillcolor="rgba(127,255,255,0.07)"))
    fig_hist.add_vline(x=hist_mode,   line_dash="dash", line_color="#f472b6", line_width=1.5,
                       annotation_text="Mode",   annotation_font_color="#f472b6")
    fig_hist.add_vline(x=hist_median, line_dash="dot",  line_color="#a78bfa", line_width=1.5,
                       annotation_text="Median", annotation_font_color="#a78bfa",
                       annotation_position="bottom right")
    fig_hist.add_vline(x=hist_mean,   line_dash="dot",  line_color="#fbbf24", line_width=1.5,
                       annotation_text="Mean",   annotation_font_color="#fbbf24",
                       annotation_position="top left")
    fig_hist.update_layout(
        height=250, showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#94a3b8"),
        xaxis=dict(title="FHR (bpm)", gridcolor="rgba(255,255,255,0.04)", zeroline=False),
        yaxis=dict(title="Density", gridcolor="rgba(255,255,255,0.06)", zeroline=False,
                   showticklabels=False),
        margin=dict(l=40, r=40, t=30, b=40),
    )
    st.plotly_chart(fig_hist, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 4 – RISK RADAR
# ══════════════════════════════════════════════
with tab4:
    st.markdown('<p class="section-header">Multi-parameter Risk Radar</p>', unsafe_allow_html=True)

    def norm(val, lo, hi):
        return max(0.0, min(1.0, (val - lo) / max(hi - lo, 1e-9)))

    categories = [
        "FHR Baseline", "Accelerations", "Fetal Movement", "Mean STV",
        "Abnormal STV", "Light Decel", "Severe Decel", "LTV Mean",
    ]
    scores = [round(s * 10, 1) for s in [
        norm(baseline_value,          110, 160),
        norm(accelerations,           0.001, 0.010),
        norm(fetal_movement,          0.0, 0.5),
        norm(mean_stv,                0.5, 7.0),
        1 - norm(abnormal_stv,        0, 100),
        1 - norm(light_decelerations, 0, 0.015),
        1 - norm(severe_decelerations,0, 0.005),
        norm(mean_ltv,                0, 30),
    ]]

    col_r, col_s = st.columns([3, 2], gap="large")
    with col_r:
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=scores + [scores[0]], theta=categories + [categories[0]],
            fill="toself", fillcolor="rgba(124,58,237,0.18)",
            line=dict(color="#a78bfa", width=2), name="Patient",
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=[7] * len(categories) + [7], theta=categories + [categories[0]],
            fill="toself", fillcolor="rgba(52,211,153,0.05)",
            line=dict(color="rgba(52,211,153,0.40)", width=1.5, dash="dot"),
            name="Normal Threshold",
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0, 10],
                                gridcolor="rgba(255,255,255,0.07)",
                                tickfont=dict(color="#64748b", size=9),
                                linecolor="rgba(255,255,255,0.06)"),
                angularaxis=dict(gridcolor="rgba(255,255,255,0.07)",
                                 linecolor="rgba(255,255,255,0.06)",
                                 tickfont=dict(color="#94a3b8", size=11)),
            ),
            showlegend=True,
            legend=dict(font=dict(color="#94a3b8"), bgcolor="rgba(0,0,0,0)"),
            paper_bgcolor="rgba(0,0,0,0)", font=dict(family="DM Sans"),
            height=420, margin=dict(l=80, r=80, t=40, b=40),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_s:
        st.markdown("#### Parameter Scores")
        param_df = pd.DataFrame({
            "Parameter":  categories,
            "Score (/10)": scores,
            "Status": ["✅ Normal" if s >= 6 else "⚠️ Borderline" if s >= 4 else "🔴 Abnormal"
                       for s in scores],
        })
        st.dataframe(
            param_df.style.applymap(
                lambda v: "color:#34d399" if "✅" in str(v) else
                          "color:#fbbf24" if "⚠️" in str(v) else "color:#f87171",
                subset=["Status"],
            ).background_gradient(subset=["Score (/10)"], cmap="RdYlGn"),
            hide_index=True, use_container_width=True, height=360,
        )

    st.markdown('<p class="section-header">Simulated 24-Hour FHR Trend</p>', unsafe_allow_html=True)
    hours = np.linspace(0, 24, 97)
    trend = baseline_value + 5 * np.sin(2 * np.pi * hours / 12) + np.random.normal(0, 3, 97)
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(x=hours, y=trend, mode="lines",
                                    line=dict(color="#7fffff", width=1.5)))
    fig_trend.add_hrect(y0=110, y1=160, fillcolor="rgba(52,211,153,0.06)", line_width=0,
                        annotation_text="Normal zone",
                        annotation_font_color="rgba(52,211,153,0.50)",
                        annotation_position="top left")
    fig_trend.update_layout(
        height=220, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans", color="#94a3b8"), showlegend=False,
        xaxis=dict(title="Hours", gridcolor="rgba(255,255,255,0.04)", zeroline=False),
        yaxis=dict(title="bpm", gridcolor="rgba(255,255,255,0.06)", range=[80, 200], zeroline=False),
        margin=dict(l=60, r=20, t=20, b=40),
    )
    st.plotly_chart(fig_trend, use_container_width=True)


# ══════════════════════════════════════════════
#  TAB 5 – REPORT
# ══════════════════════════════════════════════
with tab5:
    st.markdown('<p class="section-header">Clinical Summary Report</p>', unsafe_allow_html=True)

    recommendation = {
        "Normal":       "Continue routine monitoring. Repeat CTG in 1 week or as clinically indicated.",
        "Suspect":      "Repeat CTG within 24 hours. Consider extended monitoring and obstetric review.",
        "Pathological": "Urgent obstetric review required. Consider in-patient monitoring and delivery planning.",
    }[status]

    r, g, b = tuple(int(status_color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))

    prob_cards = "".join([
        f'<div style="background:rgba(255,255,255,0.03);border-radius:8px;padding:0.7rem 1rem;text-align:center">'
        f'<div style="color:#64748b;font-size:0.72rem;text-transform:uppercase">{lbl}</div>'
        f'<div style="color:{c};font-size:1.2rem;font-weight:600">{proba_dict.get(cls, 0)}%</div>'
        f'</div>'
        for cls, lbl, c in [(1, "Normal", "#34d399"), (2, "Suspect", "#fbbf24"), (3, "Pathological", "#f87171")]
    ])

    st.markdown(f"""
    <div style="background:rgba(255,255,255,0.03);border-radius:16px;padding:2rem;
                border:1px solid rgba(255,255,255,0.07)">

      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:1.5rem">
        <div>
          <div style="font-family:'DM Serif Display',serif;font-size:1.5rem;color:#e2e8f0">
            Fetal Wellbeing Assessment
          </div>
          <div style="color:#64748b;font-size:0.85rem;margin-top:4px">
            Generated: {time.strftime("%d %b %Y, %H:%M")} · Random Forest Classifier
          </div>
        </div>
        <span class="{badge_cls}" style="font-size:1rem;padding:6px 20px">{status}</span>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin-bottom:1rem">
        <div style="background:rgba(255,255,255,0.03);border-radius:10px;padding:1rem">
          <div style="color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:.1em;margin-bottom:.5rem">Patient</div>
          <div style="color:#e2e8f0"><b>{patient_name}</b> · Age {age}</div>
          <div style="color:#94a3b8;font-size:0.9rem">GA {ga_weeks}+{ga_days} weeks</div>
        </div>
        <div style="background:rgba(255,255,255,0.03);border-radius:10px;padding:1rem">
          <div style="color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:.1em;margin-bottom:.5rem">RF Prediction</div>
          <div style="color:{status_color};font-weight:600">{status} (Class {pred_class})</div>
          <div style="color:#94a3b8;font-size:0.9rem">Confidence: {proba_dict[pred_class]}% &nbsp;|&nbsp; Model Acc: {model_acc*100:.1f}%</div>
        </div>
      </div>

      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:0.7rem;margin-bottom:1rem">
        {prob_cards}
      </div>

      <div style="background:rgba(255,255,255,0.03);border-radius:10px;padding:1rem;margin-bottom:1rem">
        <div style="color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:.1em;margin-bottom:.5rem">CTG Findings</div>
        <div style="color:#cbd5e1;font-size:0.92rem;line-height:1.7">
          FHR baseline <b>{baseline_value} bpm</b> · Accelerations <b>{accelerations:.3f}/sec</b> ·
          Fetal movement <b>{fetal_movement:.3f}/sec</b> · Uterine contractions <b>{uterine_contractions:.3f}/sec</b>.<br>
          Light decelerations <b>{light_decelerations:.3f}</b> · Severe <b>{severe_decelerations:.3f}</b> ·
          Prolonged <b>{prolongued_decelerations:.3f}/sec</b>.
        </div>
      </div>

      <div style="background:rgba(255,255,255,0.03);border-radius:10px;padding:1rem;margin-bottom:1rem">
        <div style="color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:.1em;margin-bottom:.5rem">Variability & Histogram</div>
        <div style="color:#cbd5e1;font-size:0.92rem;line-height:1.7">
          Abnormal STV <b>{abnormal_stv}%</b> · Mean STV <b>{mean_stv} bpm</b> ·
          Abnormal LTV time <b>{pct_abnormal_ltv}%</b> · Mean LTV <b>{mean_ltv} bpm</b>.<br>
          Histogram — Width <b>{hist_width}</b>, Mode <b>{hist_mode}</b>, Mean <b>{hist_mean}</b>,
          Median <b>{hist_median}</b>, Variance <b>{hist_variance}</b>, Tendency <b>{hist_tendency:+d}</b>.
        </div>
      </div>

      <div style="background:rgba({r},{g},{b},0.12);border-left:4px solid {status_color};
                  border-radius:10px;padding:1rem">
        <div style="color:{status_color};font-weight:600;font-size:0.9rem;margin-bottom:.3rem">RECOMMENDATION</div>
        <div style="color:#cbd5e1;font-size:0.92rem">{recommendation}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("📥  Export Report as CSV"):
        fields = [
            "Patient", "Age", "GA", "Baseline FHR", "Accelerations", "Fetal Movement",
            "Uterine Contractions", "Light Decel", "Severe Decel", "Prolonged Decel",
            "Abnormal STV %", "Mean STV", "Abnormal LTV %", "Mean LTV",
            "Hist Width", "Hist Min", "Hist Max", "Hist Peaks", "Hist Zeroes",
            "Hist Mode", "Hist Mean", "Hist Median", "Hist Variance", "Hist Tendency",
            "RF Prediction", "Normal %", "Suspect %", "Pathological %", "Model Accuracy",
        ]
        values = [
            patient_name, age, f"{ga_weeks}+{ga_days}", baseline_value,
            accelerations, fetal_movement, uterine_contractions,
            light_decelerations, severe_decelerations, prolongued_decelerations,
            abnormal_stv, mean_stv, pct_abnormal_ltv, mean_ltv,
            hist_width, hist_min, hist_max, hist_peaks, hist_zeroes,
            hist_mode, hist_mean, hist_median, hist_variance, hist_tendency,
            status, proba_dict.get(1, 0), proba_dict.get(2, 0), proba_dict.get(3, 0),
            f"{model_acc*100:.2f}%",
        ]
        csv = pd.DataFrame({"Field": fields, "Value": values}).to_csv(index=False)
        st.download_button("⬇  Download CSV", csv, "fetal_health_report.csv", "text/csv")


# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<p style="color:#334155;font-size:0.75rem;text-align:center">'
    '⚕️ FetalCare Monitor · Random Forest trained on 2,126 CTG records · '
    'For clinical decision support only · Not a substitute for professional medical advice.</p>',
    unsafe_allow_html=True,
)
Terminal: Select Default Profile"