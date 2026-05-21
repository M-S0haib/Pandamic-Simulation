"""
app.py
──────
Pandemic ABM + Deep Learning — Streamlit GUI
Run with:  streamlit run app.py
"""

import io
import time
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

warnings.filterwarnings("ignore")

# ─── Page Config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Pandemic ABM + DL",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
    /* Main background */
    .main { background-color: #0e1117; }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1e2130, #252a3a);
        border: 1px solid #2e3450;
        border-radius: 12px;
        padding: 18px 22px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-card .label {
        font-size: 0.78rem;
        color: #8892b0;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 4px;
    }
    .metric-card .value {
        font-size: 1.9rem;
        font-weight: 700;
        color: #e2e8f0;
    }
    .metric-card .sub {
        font-size: 0.75rem;
        color: #64ffda;
        margin-top: 2px;
    }

    /* Section headers */
    .section-header {
        font-size: 1.35rem;
        font-weight: 700;
        color: #64ffda;
        border-bottom: 2px solid #1e3a5f;
        padding-bottom: 6px;
        margin: 20px 0 14px 0;
    }

    /* Outbreak badge */
    .badge-outbreak {
        background: #ff4b4b22;
        color: #ff4b4b;
        border: 1px solid #ff4b4b66;
        border-radius: 999px;
        padding: 3px 14px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-contained {
        background: #00c85322;
        color: #00c853;
        border: 1px solid #00c85366;
        border-radius: 999px;
        padding: 3px 14px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    /* Sidebar title */
    section[data-testid="stSidebar"] h1 {
        color: #64ffda;
        font-size: 1.1rem;
    }

    /* Streamlit element tweaks */
    div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid #64ffda33;
        background: linear-gradient(135deg, #1a2744, #1e3355);
        color: #64ffda;
        transition: all 0.2s;
    }
    .stButton>button:hover {
        border-color: #64ffda;
        box-shadow: 0 0 12px #64ffda33;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─── Colour palette for charts ────────────────────────────────────────────────

COLOURS = {
    "S": "#4fc3f7",   # blue
    "I": "#ef5350",   # red
    "R": "#66bb6a",   # green
    "accent": "#64ffda",
    "warn": "#ffca28",
    "bg": "#0e1117",
    "card": "#1e2130",
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(30,33,48,0.6)",
    font=dict(color="#c9d1d9", family="Inter, sans-serif"),
    margin=dict(l=40, r=20, t=40, b=40),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    xaxis=dict(gridcolor="#1e3450", linecolor="#1e3450"),
    yaxis=dict(gridcolor="#1e3450", linecolor="#1e3450"),
)


# ─── Helper widgets ───────────────────────────────────────────────────────────

def metric_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="sub">{sub}</div>' if sub else ""
    return (
        f'<div class="metric-card">'
        f'<div class="label">{label}</div>'
        f'<div class="value">{value}</div>'
        f"{sub_html}</div>"
    )


def infection_curve_fig(history: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history.index, y=history["Susceptible"],
        name="Susceptible", line=dict(color=COLOURS["S"], width=2.5),
        fill="tozeroy", fillcolor=f"rgba(79,195,247,0.08)",
    ))
    fig.add_trace(go.Scatter(
        x=history.index, y=history["Infected"],
        name="Infected", line=dict(color=COLOURS["I"], width=2.5),
        fill="tozeroy", fillcolor=f"rgba(239,83,80,0.08)",
    ))
    fig.add_trace(go.Scatter(
        x=history.index, y=history["Recovered"],
        name="Recovered", line=dict(color=COLOURS["R"], width=2.5),
        fill="tozeroy", fillcolor=f"rgba(102,187,106,0.08)",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="SIR Infection Curve",
        xaxis_title="Time Step",
        yaxis_title="Number of Agents",
        height=380,
    )
    return fig


def grid_heatmap_fig(grid_arr: np.ndarray) -> go.Figure:
    colour_scale = [
        [0.00, COLOURS["S"]],
        [0.50, COLOURS["I"]],
        [1.00, COLOURS["R"]],
    ]
    fig = go.Figure(go.Heatmap(
        z=grid_arr.T,
        colorscale=colour_scale,
        showscale=True,
        colorbar=dict(
            tickvals=[0, 1, 2],
            ticktext=["Susceptible", "Infected", "Recovered"],
            tickfont=dict(color="#c9d1d9"),
        ),
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="Agent Grid (Final State)",
        xaxis=dict(showticklabels=False, gridcolor="rgba(0,0,0,0)"),
        yaxis=dict(showticklabels=False, gridcolor="rgba(0,0,0,0)"),
        height=340,
    )
    return fig


# ─── Page: Home ──────────────────────────────────────────────────────────────

def page_home():
    st.markdown(
        """
        <div style='text-align:center; padding: 10px 0 20px'>
            <div style='font-size:3.5rem'>🦠</div>
            <h1 style='color:#64ffda; margin-bottom:4px; font-size:2.2rem'>
                Pandemic ABM + Deep Learning
            </h1>
            <p style='color:#8892b0; font-size:1.05rem; max-width:620px; margin:auto'>
                Simulating epidemic dynamics with Agent-Based Modeling and predicting
                outbreak severity using Artificial Neural Networks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Team info
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(metric_card("Team Member 1", "Muhammad Sohaib", "BAI-24S-007"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Team Member 2", "Shamoon Ahmed", "BAI-24S-014"), unsafe_allow_html=True)

    st.markdown("---")

    # Pipeline overview
    st.markdown('<div class="section-header">📌 Project Pipeline</div>', unsafe_allow_html=True)
    steps = [
        ("🔬", "Simulation", "Run an SIR Agent-Based Model on a configurable population grid. Each agent moves, spreads disease, and recovers stochastically."),
        ("📊", "Dataset Generation", "Execute 50–500 simulation runs across a swept parameter space and export a structured CSV dataset."),
        ("🧠", "Model Training", "Train two ANNs on the dataset: one for peak-infection regression, one for binary outbreak classification."),
        ("📈", "Factor Analysis", "Rank input parameters by their influence on outbreak severity using permutation importance and optional SHAP analysis."),
    ]
    cols = st.columns(4)
    for col, (icon, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="metric-card" style="text-align:left; min-height:160px">
                    <div style="font-size:1.8rem; margin-bottom:6px">{icon}</div>
                    <div style="font-size:1rem; font-weight:700; color:#e2e8f0; margin-bottom:6px">{title}</div>
                    <div style="font-size:0.78rem; color:#8892b0; line-height:1.5">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # Tech stack
    st.markdown('<div class="section-header">🛠 Technology Stack</div>', unsafe_allow_html=True)
    tech = {
        "Mesa 2.x":         "Agent-Based Modeling framework",
        "TensorFlow / Keras": "ANN model building & training",
        "Streamlit":        "Interactive web GUI",
        "Plotly":           "Interactive visualisations",
        "scikit-learn":     "Preprocessing & metrics",
        "SHAP (optional)":  "SHapley Additive exPlanations",
    }
    tc = st.columns(3)
    for i, (k, v) in enumerate(tech.items()):
        with tc[i % 3]:
            st.markdown(
                f'<div class="metric-card" style="text-align:left; padding:12px 16px">'
                f'<span style="color:#64ffda;font-weight:700">{k}</span>'
                f'<br><span style="color:#8892b0;font-size:0.8rem">{v}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.info("👈 Use the sidebar to navigate between pipeline stages.")


# ─── Page: Simulation ─────────────────────────────────────────────────────────

def page_simulation():
    st.markdown("## 🔬 Single Simulation Run")
    st.markdown("Configure the parameters and run an SIR agent-based simulation.")

    # ── Parameter controls ────────────────────────────────────────────────────
    with st.form("sim_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            population = st.slider("Population Size", 100, 2000, 500, 50)
            infection_rate = st.slider("Infection Rate", 0.05, 0.95, 0.30, 0.05)
        with c2:
            recovery_rate = st.slider("Recovery Rate", 0.01, 0.50, 0.10, 0.01)
            mobility = st.selectbox("Mobility Level", ["Low", "Medium", "High"], index=1)
        with c3:
            initial_infected = st.slider("Initial Infected", 1, 20, 5)
            max_steps = st.slider("Max Simulation Steps", 50, 500, 200, 50)

        run_btn = st.form_submit_button("▶ Run Simulation", use_container_width=True)

    if run_btn:
        params = dict(
            population=population,
            infection_rate=infection_rate,
            recovery_rate=recovery_rate,
            mobility=mobility,
            initial_infected=initial_infected,
        )

        with st.spinner("Running simulation…"):
            try:
                from pandemic_abm import run_single_simulation, PandemicModel

                model = PandemicModel(**params)
                history = model.run(max_steps=max_steps)
                stats = model.get_final_stats(history)
                grid_snap = model.get_grid_snapshot()

                st.session_state["last_sim_history"] = history
                st.session_state["last_sim_stats"] = stats
                st.session_state["last_sim_grid"] = grid_snap
                st.session_state["last_sim_params"] = params
            except ImportError:
                st.error("Mesa is not installed. Run `pip install mesa==2.3.0`")
                return
            except Exception as exc:
                st.error(f"Simulation error: {exc}")
                return

    # ── Results ───────────────────────────────────────────────────────────────
    if "last_sim_history" not in st.session_state:
        st.info("Configure parameters above and click **Run Simulation** to start.")
        return

    history = st.session_state["last_sim_history"]
    stats   = st.session_state["last_sim_stats"]
    grid    = st.session_state["last_sim_grid"]

    # ── KPI cards ─────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📊 Simulation Results</div>', unsafe_allow_html=True)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(metric_card("Peak Infected", f"{stats['peak_infected']:,}", "agents"), unsafe_allow_html=True)
    k2.markdown(metric_card("Total Infected", f"{stats['total_infected']:,}", "cumulative"), unsafe_allow_html=True)
    k3.markdown(metric_card("Duration", f"{stats['epidemic_duration']}", "steps"), unsafe_allow_html=True)
    k4.markdown(metric_card("Attack Rate", f"{stats['attack_rate']}%", "of population"), unsafe_allow_html=True)
    badge_cls = "badge-outbreak" if stats["outbreak"] else "badge-contained"
    badge_txt = "MAJOR OUTBREAK" if stats["outbreak"] else "CONTAINED"
    k5.markdown(
        f'<div class="metric-card"><div class="label">Outbreak Status</div>'
        f'<div style="margin-top:8px"><span class="{badge_cls}">{badge_txt}</span></div></div>',
        unsafe_allow_html=True,
    )

    # ── Charts ────────────────────────────────────────────────────────────────
    ch1, ch2 = st.columns([2, 1])
    with ch1:
        st.plotly_chart(infection_curve_fig(history), use_container_width=True)
    with ch2:
        st.plotly_chart(grid_heatmap_fig(grid), use_container_width=True)

    # ── Phase chart (pie) ─────────────────────────────────────────────────────
    final_S = int(history["Susceptible"].iloc[-1])
    final_I = int(history["Infected"].iloc[-1])
    final_R = int(history["Recovered"].iloc[-1])
    pie = go.Figure(go.Pie(
        labels=["Susceptible", "Infected", "Recovered"],
        values=[final_S, final_I, final_R],
        marker=dict(colors=[COLOURS["S"], COLOURS["I"], COLOURS["R"]]),
        hole=0.45,
        textinfo="label+percent",
    ))
    pie.update_layout(**PLOTLY_LAYOUT, title="Final Population Distribution", height=300)

    with st.expander("📌 Final Population Breakdown", expanded=False):
        st.plotly_chart(pie, use_container_width=True)

    # ── Download history ──────────────────────────────────────────────────────
    csv_bytes = history.to_csv().encode()
    st.download_button(
        "⬇ Download Infection Curve CSV",
        csv_bytes,
        file_name="infection_curve.csv",
        mime="text/csv",
    )


# ─── Page: Dataset Generation ────────────────────────────────────────────────

def page_dataset():
    st.markdown("## 📊 Dataset Generation")
    st.markdown(
        "Run multiple simulations across a swept parameter space to build a dataset for ML training."
    )

    # ── Form ──────────────────────────────────────────────────────────────────
    with st.form("batch_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            n_runs = st.slider("Number of Simulations", 20, 500, 100, 10)
            pop_min, pop_max = st.slider("Population Range", 100, 2000, (500, 2000), 100)
        with c2:
            inf_min, inf_max = st.slider("Infection Rate Range", 0.05, 0.95, (0.10, 0.90), 0.05)
            rec_min, rec_max = st.slider("Recovery Rate Range", 0.01, 0.50, (0.05, 0.30), 0.01)
        with c3:
            mob_opts = st.multiselect("Mobility Levels", ["Low", "Medium", "High"], default=["Low", "Medium", "High"])
            init_min, init_max = st.slider("Initial Infected Range", 1, 20, (1, 10))
            max_steps = st.slider("Max Steps per Run", 100, 500, 200, 50)

        gen_btn = st.form_submit_button("🚀 Generate Dataset", use_container_width=True)

    if gen_btn:
        if not mob_opts:
            st.warning("Select at least one mobility level.")
            return

        progress_bar = st.progress(0)
        status_txt   = st.empty()

        try:
            from pandemic_abm import run_batch_simulations
        except ImportError:
            st.error("Mesa is not installed. Run `pip install mesa==2.3.0`")
            return

        def upd(pct: float):
            progress_bar.progress(pct)
            status_txt.text(f"Running simulation {int(pct * n_runs)}/{n_runs}…")

        t0 = time.time()
        with st.spinner("Generating dataset…"):
            try:
                df = run_batch_simulations(
                    n_runs=n_runs,
                    pop_range=(pop_min, pop_max),
                    inf_range=(inf_min, inf_max),
                    rec_range=(rec_min, rec_max),
                    mob_options=mob_opts,
                    init_inf_range=(init_min, init_max),
                    max_steps=max_steps,
                    progress_callback=upd,
                )
                elapsed = time.time() - t0
                progress_bar.progress(1.0)
                status_txt.success(f"✅ {len(df)} runs completed in {elapsed:.1f}s")
                st.session_state["dataset"] = df
            except Exception as exc:
                st.error(f"Batch error: {exc}")
                return

    # ── Load existing ─────────────────────────────────────────────────────────
    if "dataset" not in st.session_state:
        st.info("Alternatively, upload an existing dataset:")
        uploaded = st.file_uploader("Upload CSV Dataset", type="csv")
        if uploaded:
            try:
                df = pd.read_csv(uploaded)
                required = {"population", "infection_rate", "recovery_rate", "mobility",
                            "initial_infected", "peak_infected", "outbreak"}
                if not required.issubset(df.columns):
                    st.error(f"Missing columns: {required - set(df.columns)}")
                else:
                    st.session_state["dataset"] = df
                    st.success(f"Loaded {len(df)} rows from uploaded file.")
            except Exception as exc:
                st.error(str(exc))
        return

    df = st.session_state["dataset"]

    # ── Preview ───────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">🗄 Dataset Preview</div>', unsafe_allow_html=True)
    kc = st.columns(4)
    kc[0].markdown(metric_card("Total Runs", str(len(df))), unsafe_allow_html=True)
    kc[1].markdown(metric_card("Major Outbreaks", str(df["outbreak"].sum()), f"{df['outbreak'].mean()*100:.1f}%"), unsafe_allow_html=True)
    kc[2].markdown(metric_card("Avg Peak Infected", f"{df['peak_infected'].mean():.0f}", "agents"), unsafe_allow_html=True)
    kc[3].markdown(metric_card("Avg Duration", f"{df['epidemic_duration'].mean():.0f}", "steps"), unsafe_allow_html=True)

    st.dataframe(df.head(20), use_container_width=True)

    # ── EDA plots ─────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📈 Exploratory Analysis</div>', unsafe_allow_html=True)

    # Distribution of peak infected
    ec1, ec2 = st.columns(2)
    with ec1:
        fig_hist = px.histogram(
            df, x="peak_infected", color="outbreak",
            nbins=30,
            color_discrete_map={0: COLOURS["S"], 1: COLOURS["I"]},
            labels={"outbreak": "Major Outbreak", "peak_infected": "Peak Infected"},
            title="Peak Infected Distribution",
        )
        fig_hist.update_layout(**PLOTLY_LAYOUT, height=320)
        st.plotly_chart(fig_hist, use_container_width=True)

    with ec2:
        fig_scatter = px.scatter(
            df, x="infection_rate", y="peak_infected",
            color="mobility", size="population",
            color_discrete_sequence=px.colors.qualitative.Pastel,
            title="Infection Rate vs Peak Infected",
            labels={"infection_rate": "Infection Rate", "peak_infected": "Peak Infected"},
        )
        fig_scatter.update_layout(**PLOTLY_LAYOUT, height=320)
        st.plotly_chart(fig_scatter, use_container_width=True)

    # Correlation heatmap
    ec3, ec4 = st.columns(2)
    with ec3:
        num_cols = ["population", "infection_rate", "recovery_rate", "initial_infected",
                    "peak_infected", "total_infected", "epidemic_duration"]
        corr = df[num_cols].corr()
        fig_corr = px.imshow(
            corr, text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            title="Feature Correlation Matrix",
        )
        fig_corr.update_layout(**PLOTLY_LAYOUT, height=360)
        st.plotly_chart(fig_corr, use_container_width=True)

    with ec4:
        mob_outbreak = df.groupby("mobility")["outbreak"].mean().reset_index()
        fig_bar = px.bar(
            mob_outbreak, x="mobility", y="outbreak",
            color="mobility",
            color_discrete_sequence=[COLOURS["S"], COLOURS["accent"], COLOURS["I"]],
            title="Outbreak Rate by Mobility Level",
            labels={"outbreak": "Outbreak Rate", "mobility": "Mobility Level"},
        )
        fig_bar.update_layout(**PLOTLY_LAYOUT, height=360, showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    # ── Download ──────────────────────────────────────────────────────────────
    csv_dl = df.to_csv(index=False).encode()
    st.download_button(
        "⬇ Download Full Dataset (CSV)",
        csv_dl,
        file_name="pandemic_dataset.csv",
        mime="text/csv",
    )


# ─── Page: Model Training ────────────────────────────────────────────────────

def page_training():
    st.markdown("## 🧠 ANN Model Training")
    st.markdown(
        "Train two Artificial Neural Networks on the simulation dataset:\n"
        "- **Regression** — predict peak infection count\n"
        "- **Classification** — predict whether a major outbreak will occur"
    )

    if "dataset" not in st.session_state:
        st.warning("No dataset loaded. Please generate or upload a dataset in the **Dataset Generation** page first.")
        return

    df = st.session_state["dataset"]
    st.success(f"Using dataset with **{len(df)}** rows.")

    # ── Hyperparameters ───────────────────────────────────────────────────────
    with st.form("train_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            epochs = st.slider("Epochs", 20, 300, 100, 10)
        with c2:
            batch_size = st.slider("Batch Size", 8, 64, 16, 8)
        with c3:
            test_size = st.slider("Test Split (%)", 10, 40, 20, 5) / 100

        train_btn = st.form_submit_button("🏋 Train Models", use_container_width=True)

    if train_btn:
        try:
            from ml_pipeline import train_pipeline, FEATURE_LABELS
        except ImportError as e:
            st.error(f"Import error: {e}. Ensure tensorflow and scikit-learn are installed.")
            return

        progress_bar = st.progress(0)
        status_txt   = st.empty()

        def upd(pct: float):
            progress_bar.progress(pct)
            phase = "Regression" if pct < 0.52 else "Classification"
            status_txt.text(f"Training {phase} model… {int(pct*100)}%")

        with st.spinner("Training models… (this may take a minute)"):
            try:
                results = train_pipeline(
                    df,
                    epochs=epochs,
                    batch_size=batch_size,
                    test_size=test_size,
                    progress_fn=upd,
                )
                progress_bar.progress(1.0)
                status_txt.success("✅ Training complete!")
                st.session_state["model_results"] = results
                st.session_state["feature_labels"] = FEATURE_LABELS
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                return

    # ── Show results ──────────────────────────────────────────────────────────
    if "model_results" not in st.session_state:
        st.info("Set hyperparameters above and click **Train Models**.")
        return

    results = st.session_state["model_results"]
    metrics = results["metrics"]

    # KPI cards
    st.markdown('<div class="section-header">📊 Model Performance</div>', unsafe_allow_html=True)
    mc = st.columns(4)
    mc[0].markdown(metric_card("Regression RMSE", f"{metrics['reg_rmse']:.1f}", "agents"), unsafe_allow_html=True)
    mc[1].markdown(metric_card("Regression R²",   f"{metrics['reg_r2']:.3f}",   "↑ higher is better"), unsafe_allow_html=True)
    mc[2].markdown(metric_card("Classification Accuracy", f"{metrics['cls_accuracy']*100:.1f}%", ""), unsafe_allow_html=True)
    mc[3].markdown(metric_card("Classification F1",       f"{metrics['cls_f1']:.3f}", "weighted"), unsafe_allow_html=True)

    # ── Training curves ───────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📉 Training Curves</div>', unsafe_allow_html=True)
    tc1, tc2 = st.columns(2)

    with tc1:
        rh = results["reg_history"]
        fig_rl = go.Figure()
        fig_rl.add_trace(go.Scatter(y=rh["loss"], name="Train Loss", line=dict(color=COLOURS["I"])))
        fig_rl.add_trace(go.Scatter(y=rh["val_loss"], name="Val Loss", line=dict(color=COLOURS["warn"], dash="dash")))
        fig_rl.update_layout(**PLOTLY_LAYOUT, title="Regression — Loss (MSE)", xaxis_title="Epoch", yaxis_title="MSE", height=300)
        st.plotly_chart(fig_rl, use_container_width=True)

    with tc2:
        ch = results["cls_history"]
        fig_cl = go.Figure()
        fig_cl.add_trace(go.Scatter(y=ch["accuracy"], name="Train Acc", line=dict(color=COLOURS["S"])))
        fig_cl.add_trace(go.Scatter(y=ch["val_accuracy"], name="Val Acc", line=dict(color=COLOURS["accent"], dash="dash")))
        fig_cl.update_layout(**PLOTLY_LAYOUT, title="Classification — Accuracy", xaxis_title="Epoch", yaxis_title="Accuracy", height=300)
        st.plotly_chart(fig_cl, use_container_width=True)

    # ── Actual vs Predicted (regression) ─────────────────────────────────────
    st.markdown('<div class="section-header">🎯 Predictions</div>', unsafe_allow_html=True)
    pc1, pc2 = st.columns(2)

    with pc1:
        fig_avp = go.Figure()
        yr_test = results["yr_test"]
        yr_pred = results["yr_pred"]
        fig_avp.add_trace(go.Scatter(
            x=yr_test, y=yr_pred,
            mode="markers",
            marker=dict(color=COLOURS["accent"], opacity=0.65, size=7),
            name="Predictions",
        ))
        mn, mx = float(min(yr_test.min(), yr_pred.min())), float(max(yr_test.max(), yr_pred.max()))
        fig_avp.add_trace(go.Scatter(
            x=[mn, mx], y=[mn, mx],
            mode="lines",
            line=dict(color=COLOURS["I"], dash="dash"),
            name="Perfect Fit",
        ))
        fig_avp.update_layout(
            **PLOTLY_LAYOUT,
            title="Regression — Actual vs Predicted Peak Infected",
            xaxis_title="Actual",
            yaxis_title="Predicted",
            height=350,
        )
        st.plotly_chart(fig_avp, use_container_width=True)

    with pc2:
        # Confusion matrix
        cm = np.array(metrics["cls_cm"])
        labels = ["Contained (0)", "Outbreak (1)"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=labels, y=labels,
            color_continuous_scale="Blues",
            title="Classification — Confusion Matrix",
        )
        fig_cm.update_layout(**PLOTLY_LAYOUT, height=350)
        st.plotly_chart(fig_cm, use_container_width=True)

    st.success("✅ Trained models are saved in session and ready for Factor Analysis.")


# ─── Page: Factor Analysis ───────────────────────────────────────────────────

def page_analysis():
    st.markdown("## 📈 Factor Analysis")
    st.markdown(
        "Identify which parameters most strongly influence pandemic spread "
        "using **Permutation Feature Importance** and optional **SHAP analysis**."
    )

    if "model_results" not in st.session_state:
        st.warning("No trained models found. Please train models in the **Model Training** page first.")
        return

    results        = st.session_state["model_results"]
    feature_labels = st.session_state.get("feature_labels", [
        "Population Size", "Infection Rate", "Recovery Rate", "Mobility Level", "Initial Infected"
    ])

    try:
        from ml_pipeline import permutation_importance, shap_importance
    except ImportError as e:
        st.error(str(e))
        return

    # ── Permutation Importance ────────────────────────────────────────────────
    st.markdown('<div class="section-header">⚡ Permutation Feature Importance (Fast)</div>', unsafe_allow_html=True)
    st.markdown("Each feature is randomly shuffled; the drop in model performance measures its importance.")

    if st.button("Compute Permutation Importance", key="perm_btn"):
        with st.spinner("Computing permutation importance…"):
            reg_imp = permutation_importance(
                results["reg_model"], results["X_test"],
                results["yr_test"], feature_labels, task="regression",
            )
            cls_imp = permutation_importance(
                results["cls_model"], results["X_test"],
                results["yc_test"], feature_labels, task="classification",
            )
            st.session_state["perm_reg"] = reg_imp
            st.session_state["perm_cls"] = cls_imp

    if "perm_reg" in st.session_state:
        ri = st.session_state["perm_reg"]
        ci = st.session_state["perm_cls"]

        p1, p2 = st.columns(2)
        with p1:
            fig_ri = px.bar(
                ri, x="Importance", y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale=[[0, COLOURS["card"]], [1, COLOURS["I"]]],
                title="Regression — Feature Importance<br><sup>Increase in MSE on shuffling</sup>",
            )
            fig_ri.update_layout(**PLOTLY_LAYOUT, height=340, showlegend=False,
                                 yaxis=dict(categoryorder="total ascending", gridcolor="#1e3450", linecolor="#1e3450"),
                                 xaxis=dict(gridcolor="#1e3450", linecolor="#1e3450"))
            st.plotly_chart(fig_ri, use_container_width=True)

        with p2:
            fig_ci = px.bar(
                ci, x="Importance", y="Feature",
                orientation="h",
                color="Importance",
                color_continuous_scale=[[0, COLOURS["card"]], [1, COLOURS["S"]]],
                title="Classification — Feature Importance<br><sup>Decrease in accuracy on shuffling</sup>",
            )
            fig_ci.update_layout(**PLOTLY_LAYOUT, height=340, showlegend=False,
                                 yaxis=dict(categoryorder="total ascending", gridcolor="#1e3450", linecolor="#1e3450"),
                                 xaxis=dict(gridcolor="#1e3450", linecolor="#1e3450"))
            st.plotly_chart(fig_ci, use_container_width=True)

        # ── Key insight text ──────────────────────────────────────────────────
        top_reg = ri.iloc[0]["Feature"]
        top_cls = ci.iloc[0]["Feature"]
        st.info(
            f"🔍 **Key Findings:**  \n"
            f"- For predicting **peak infection count**, the most influential factor is **{top_reg}**.  \n"
            f"- For **outbreak classification**, the most decisive factor is **{top_cls}**."
        )

    else:
        st.info("Click **Compute Permutation Importance** to start analysis.")

    # ── SHAP Analysis (optional) ──────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-header">🔬 SHAP Analysis (Optional — Slower)</div>', unsafe_allow_html=True)
    st.markdown(
        "SHAP (SHapley Additive exPlanations) assigns each feature a contribution "
        "to every prediction. **Requires the `shap` package and takes ~60 seconds.**"
    )

    model_choice = st.radio("Model for SHAP", ["Regression (Peak Infected)", "Classification (Outbreak)"], horizontal=True)

    if st.button("🧮 Compute SHAP Values", key="shap_btn"):
        model = results["reg_model"] if "Regression" in model_choice else results["cls_model"]

        with st.spinner("Computing SHAP values… (this may take 1–2 minutes)"):
            shap_res = shap_importance(
                model=model,
                X_train=results["X_train"],
                X_test=results["X_test"],
                feature_labels=feature_labels,
            )

        if shap_res.get("error"):
            st.error(f"SHAP error: {shap_res['error']}")
        else:
            st.session_state["shap_res"] = shap_res
            st.success("SHAP computation complete.")

    if "shap_res" in st.session_state:
        shap_res = st.session_state["shap_res"]
        df_shap  = shap_res["summary_df"]

        fig_shap = px.bar(
            df_shap, x="Mean |SHAP|", y="Feature",
            orientation="h",
            color="Mean |SHAP|",
            color_continuous_scale=[[0, COLOURS["card"]], [1, COLOURS["accent"]]],
            title="SHAP — Mean |SHAP Value| per Feature",
        )
        fig_shap.update_layout(**PLOTLY_LAYOUT, height=340, showlegend=False,
                               yaxis=dict(categoryorder="total ascending", gridcolor="#1e3450", linecolor="#1e3450"),
                               xaxis=dict(gridcolor="#1e3450", linecolor="#1e3450"))
        st.plotly_chart(fig_shap, use_container_width=True)

        st.dataframe(df_shap, use_container_width=True)


# ─── Sidebar ─────────────────────────────────────────────────────────────────

def sidebar():
    st.sidebar.markdown(
        """
        <div style='text-align:center; padding: 8px 0 16px'>
            <div style='font-size:2rem'>🦠</div>
            <h1 style='margin:4px 0 2px; font-size:1.1rem; color:#64ffda'>Pandemic ABM + DL</h1>
            <p style='color:#8892b0; font-size:0.75rem'>BAI-24S-007 · BAI-24S-014</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.sidebar.radio(
        "Navigation",
        ["🏠 Home", "🔬 Simulation", "📊 Dataset Generation", "🧠 Model Training", "📈 Factor Analysis"],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")

    # Status indicators
    st.sidebar.markdown("**Session Status**")
    ds_ok    = "✅" if "dataset"       in st.session_state else "⬜"
    model_ok = "✅" if "model_results" in st.session_state else "⬜"
    shap_ok  = "✅" if "shap_res"      in st.session_state else "⬜"
    st.sidebar.markdown(
        f"{ds_ok} Dataset loaded  \n"
        f"{model_ok} Models trained  \n"
        f"{shap_ok} SHAP computed"
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<p style='color:#8892b0; font-size:0.72rem'>"
        "Pandemic ABM + DL Project<br>"
        "BSAI 2024 · Semester Project</p>",
        unsafe_allow_html=True,
    )
    return page


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    page = sidebar()

    if page == "🏠 Home":
        page_home()
    elif page == "🔬 Simulation":
        page_simulation()
    elif page == "📊 Dataset Generation":
        page_dataset()
    elif page == "🧠 Model Training":
        page_training()
    elif page == "📈 Factor Analysis":
        page_analysis()


if __name__ == "__main__":
    main()
