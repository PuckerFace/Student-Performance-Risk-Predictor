import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
import shap
import numpy as np

st.set_page_config(
    page_title="Student Risk Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Prevent accidental text highlighting while scrolling */
    .stApp {
        user-select: none;
        -webkit-user-select: none; /* For Safari/macOS */
    }

    /* Keep your existing styles below */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px; padding: 1.2rem; color: white;
        text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .metric-card h2 { margin: 0; font-size: 2rem; }
    .metric-card p  { margin: 0; opacity: 0.85; font-size: 0.9rem; }
    .risk-high { background: linear-gradient(135deg,#e74c3c,#c0392b) !important; }
    .risk-safe { background: linear-gradient(135deg,#27ae60,#229954) !important; }
    .section-header {
        font-size: 1.4rem; font-weight: 600;
        border-left: 4px solid #3182ce; /* Updated to your custom blue! */
        padding-left: 0.8rem; margin: 1.5rem 0 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ── Loaders ──────────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    try:
        return joblib.load("student_risk_model_ui.pkl")
    except FileNotFoundError:
        return None

@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)

model    = load_model()
explainer = load_explainer(model) if model else None


# ── Sidebar ───────────────────────────────────────────────────────────────────

st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3135/3135810.png", width=50)
st.sidebar.title("Student Risk Predictor")

page = st.sidebar.radio(
    "Navigation:",
    ["🏠 Project Overview", "🔮 Risk Predictor", "🧠 Model Insights"]
)
st.sidebar.divider()

# Live risk pill — shows last prediction stored in session state
if "risk_score" in st.session_state:
    score = st.session_state["risk_score"]
    if score >= 50:
        st.sidebar.error(f"⚠️ Last result: **{score:.1f}% at-risk**")
    elif score >= 30:
        st.sidebar.warning(f"⚡ Last result: **{score:.1f}% moderate**")
    else:
        st.sidebar.success(f"✅ Last result: **{score:.1f}% on track**")

st.sidebar.markdown("### Final Project\nDeveloped by: **Bukola A**")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: RISK PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════

if page == "🔮 Risk Predictor":
    st.title("🎓 Student Risk Prediction System")
    st.write("Fill in the student's details, then click **Predict** to analyse their risk profile.")

    if model is None:
        st.error("🚨 Model not found — place `student_risk_model_ui.pkl` in the project folder.")
        st.stop()

    # ── Inputs ──────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📚 Academic Information</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        G1      = st.slider("Period 1 Grade (G1)", 0, 20, 10)
        G2      = st.slider("Period 2 Grade (G2)", 0, 20, 10)
        higher  = st.selectbox("Wants Higher Education", ["yes", "no"])
    with col2:
        studytime = st.selectbox(
            "Weekly Study Time", [1, 2, 3, 4],
            format_func=lambda x: {1:"<2 hrs", 2:"2–5 hrs", 3:"5–10 hrs", 4:">10 hrs"}[x]
        )
        absences = st.slider("Number of Absences", 0, 93, 4)
        failures = st.selectbox("Past Class Failures", [0, 1, 2, 3, 4])
    with col3:
        paid       = st.selectbox("Extra Paid Classes", ["yes", "no"], index=1)
        activities = st.selectbox("Extra-Curricular Activities", ["yes", "no"])

    st.divider()
    st.markdown('<div class="section-header">👨‍👩‍👧 Family & Personal</div>', unsafe_allow_html=True)
    col4, col5, col6 = st.columns(3)
    with col4:
        age    = st.slider("Student Age", 15, 22, 16)
        health = st.slider("Health Status (1=poor, 5=great)", 1, 5, 5)
    with col5:
        sex      = st.selectbox("Sex", ["F", "M"])
        internet = st.selectbox("Internet at Home", ["yes", "no"])
    with col6:
        romantic = st.selectbox("In a Romantic Relationship", ["yes", "no"], index=1)
        Pstatus  = st.selectbox("Parents Living Together", ["Together", "Apart"])

    st.divider()
    st.markdown('<div class="section-header">🎉 Lifestyle</div>', unsafe_allow_html=True)
    col7, col8 = st.columns(2)
    with col7:
        goout = st.slider("Going Out Frequency (1–5)", 1, 5, 3)
        Walc  = st.slider("Weekend Alcohol (1=low, 5=high)", 1, 5, 1)
    with col8:
        Dalc     = st.slider("Workday Alcohol (1=low, 5=high)", 1, 5, 1)
        freetime = st.slider("Free Time After School (1–5)", 1, 5, 3)

    st.divider()

    # ── Predict button ───────────────────────────────────────────────────────
    if st.button("🔍 Predict Risk", type="primary", use_container_width=True):

        input_data = {
            "G1": G1, "G2": G2, "absences": absences, "failures": failures,
            "age": age, "goout": goout, "Walc": Walc, "Dalc": Dalc,
            "freetime": freetime, "studytime": studytime, "health": health,
            "sex":        1 if sex == "M" else 0,
            "internet":   1 if internet == "yes" else 0,
            "higher":     1 if higher == "yes" else 0,
            "Pstatus":    1 if Pstatus == "Together" else 0,
            "paid":       1 if paid == "yes" else 0,
            "activities": 1 if activities == "yes" else 0,
            "romantic":   1 if romantic == "yes" else 0,
        }

        try:
            input_df = pd.DataFrame([input_data])[model.feature_names_in_]
        except Exception as e:
            st.error(f"Feature mismatch: {e}")
            st.stop()

        proba      = model.predict_proba(input_df)
        risk_score = float(proba[0][1]) * 100
        st.session_state["risk_score"] = risk_score

        # ── Gauge ────────────────────────────────────────────────────────────
        st.markdown('<div class="section-header">📋 Prediction Result</div>', unsafe_allow_html=True)
        gauge_col, result_col = st.columns([1, 1])

        with gauge_col:
            needle_color = "#E74C3C" if risk_score >= 50 else "#F1C40F" if risk_score >= 30 else "#2ECC71"
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_score,
                number={"suffix": "%", "font": {"size": 48, "color": needle_color}},
                title={"text": "At-Risk Score", "font": {"size": 22}},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": needle_color, "thickness": 0.25},
                    "steps": [
                        {"range": [0, 30],   "color": "#d5f5e3"},
                        {"range": [30, 60],  "color": "#fef9e7"},
                        {"range": [60, 100], "color": "#fde8e8"},
                    ],
                    "threshold": {
                        "line": {"color": needle_color, "width": 4},
                        "thickness": 0.8, "value": risk_score
                    },
                },
            ))
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

        # ── Verdict + interventions ──────────────────────────────────────────
        with result_col:
            if risk_score >= 50:
                label = "CRITICAL RISK" if risk_score >= 70 else "HIGH RISK"
                st.error(f"🚨 **{label}** — {risk_score:.1f}%")
            elif risk_score >= 30:
                st.warning(f"⚠️ **MODERATE RISK** — {risk_score:.1f}%")
            else:
                st.success(f"✅ **ON TRACK** — {risk_score:.1f}%")
                st.markdown("#### **Keep It Up!**")
                with st.expander("🔧 Maintenance"):
                 st.info(""" Continue current study habits.""")

            # Contextual interventions — collapsible to avoid wall-of-text
            flags = {
                "📅 Attendance":     absences > 10 and risk_score >= 30,
                "📚 Academics":      G2 < 10 and risk_score >= 30,
                "🍷 Lifestyle":      (Walc >= 4 or Dalc >= 4),
                "🤝 Social habits":  goout >= 4,
                "❤️ Emotional":     romantic == "yes" and risk_score >= 50,
                "🏥 Health":         health <= 3,
                "⏱ Study habits":   studytime <= 2 and risk_score >= 30,
                "🌐 Resources":      internet == "no",
                "🎯 Motivation":     higher == "no",
                "👨‍👩‍👧 Family":    Pstatus == "Apart" and risk_score >= 50,
            }
            active = [k for k, v in flags.items() if v]
            if active:
                st.markdown("**Flagged areas:**")
                for flag in active:
                    with st.expander(flag):
                        advice = {
                            "📅 Attendance":    "Contact parents. Schedule weekly check-ins to monitor attendance trends.",
                            "📚 Academics":     "Enroll in tutoring. Schedule a meeting with subject teacher.",
                            "🍷 Lifestyle":     "Discuss alcohol's impact on cognitive performance and grades.",
                            "🤝 Social habits": "Help student balance social activity with study time.",
                            "❤️ Emotional":    "Provide counselling or emotional support resources. Unhealthy relationships can severely impact focus and motivation.",
                            "🏥 Health":        "Encourage medical check-up. Poor health directly affects attendance and focus.",
                            "⏱ Study habits":  "Introduce a structured study schedule. Consider study skills workshops.",
                            "🌐 Resources":     "Contact parents/guardians to discuss the need for internet in learning. Library access may be an alternative.",
                            "🎯 Motivation":    "Explore career pathways and the value of higher education.",
                            "👨‍👩‍👧 Family":   "Provide counselling resources. Unstable home life requires pastoral care.",
                        }
                        st.info(advice.get(flag, ""))

# ── SHAP waterfall ───────────────────────────────────────────────────
        if explainer is not None:
            st.markdown('<div class="section-header">🔬 Why this prediction? (SHAP)</div>', unsafe_allow_html=True)
            st.caption("Positive values pushed the risk score **up** (toward at-risk); negative values pushed it **down** (toward safe).")

            shap_values = explainer.shap_values(input_df)
            
            # --- BULLETPROOF SHAP EXTRACTION ---
            # Handles both old (list) and new (3D array) SHAP versions for classifiers
            if isinstance(shap_values, list):
                sv = shap_values[1]  # Get Class 1 (At-Risk)
            elif len(np.shape(shap_values)) == 3:
                sv = shap_values[:, :, 1]  # Get Class 1 (At-Risk) from 3D array
            else:
                sv = shap_values
                
            # FORCE the array to be exactly 1-Dimensional to prevent Pandas errors
            sv = np.array(sv).flatten()
            # -----------------------------------

            shap_df = (
                pd.DataFrame({"feature": model.feature_names_in_, "shap": sv})
                .reindex(pd.Series(sv).abs().sort_values(ascending=False).index)
                .head(10)
                .sort_values("shap")
            )

            colors = ["#E74C3C" if v > 0 else "#2ECC71" for v in shap_df["shap"]]
            
            fig_shap = go.Figure(go.Bar(
                x=shap_df["shap"],
                y=shap_df["feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in shap_df["shap"]],
                textposition="auto", # Automatically places text inside/outside based on bar size
                textfont=dict(color="white", size=12), # Forces text to be white and readable
            ))
            
            fig_shap.update_layout(
                title={"text": "Top 10 factors for this student", "font": {"size": 18, "color": "white"}},
                xaxis_title={"text": "SHAP value (impact on risk score)", "font": {"color": "#a0aec0"}},
                yaxis_title="",
                height=400,
                margin=dict(l=10, r=40, t=50, b=20),
                plot_bgcolor="rgba(0,0,0,0)",  # Makes the chart background completely transparent
                paper_bgcolor="rgba(0,0,0,0)", # Makes the outer canvas transparent
                font=dict(color="white"),      # Makes all axis labels white
                xaxis=dict(
                    zeroline=True, 
                    zerolinecolor="white",     # Makes the center dividing line crisp and visible
                    zerolinewidth=2,
                    showgrid=True,
                    gridcolor="rgba(255,255,255,0.1)", # Adds very subtle grid lines for readability
                ),
                yaxis=dict(showgrid=False)
            )
            
            st.plotly_chart(fig_shap, use_container_width=True)
# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PROJECT OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🏠 Project Overview":
    st.title("🎓 Student Performance Prediction System")
    st.markdown(
        "<p style='text-align:center;color:gray;'>Predicting At-Risk Students Using Historical Academic & Lifestyle Data</p>",
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown('<div class="metric-card"><h2>395</h2><p>Total Students</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="metric-card risk-high"><h2>130</h2><p>⚠️ At-Risk</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="metric-card risk-safe"><h2>265</h2><p>✅ Safe</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown('<div class="metric-card"><h2>10.4</h2><p>Avg Final Grade (G3)</p></div>', unsafe_allow_html=True)

    st.divider()

    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.subheader("Problem Statement")
        st.write(
            "Early identification of at-risk students allows educators to intervene **before** it is too late. "
            "This system uses historical student data to:"
        )
        st.markdown("- 🎯 **Predict** whether a student will pass or fail.")
        st.markdown("- ⚠️ **Flag** at-risk students needing intervention.")
        st.markdown("- 📈 **Explain** the top contributing factors via SHAP.")

    with info_col2:
        st.subheader("Dataset Overview")
        st.write("**Source:** UCI Machine Learning Repository (Cortez, 2008)")
        st.markdown("""
| Property | Value |
| :--- | :--- |
| **Rows** | 395 students |
| **Features** | 33 attributes |
| **Target** | At-Risk (G3 < 10) |
| **Model** | Random Forest (100 trees) |
| **Accuracy** | 92.41% |
| **At-Risk Recall** | 96% |
""")

    st.divider()

    # Interactive charts — actually using Plotly on this page now
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_pie = px.pie(
            values=[265, 130],
            names=["Safe (passed)", "At-Risk (failed)"],
            color_discrete_sequence=["#27ae60", "#e74c3c"],
            title="Student Risk Distribution",
            hole=0.4,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        fig_pie.update_layout(showlegend=False, height=300, margin=dict(t=40, b=10, l=10, r=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with chart_col2:
        # Notice the keys are now numbers (0, 1, 2) instead of strings ('0', '1', '2')
        grade_counts = {
            0: 10, 1: 0, 2: 0, 3: 0, 4: 1, 5: 7, 6: 15, 7: 22, 
            8: 32, 9: 43, 10: 58, 11: 47, 12: 41, 13: 31, 14: 24, 
            15: 16, 16: 11, 17: 6, 18: 4, 19: 2, 20: 0
        }
        fig_g3 = px.bar(
            x=list(grade_counts.keys()),
            y=list(grade_counts.values()),
            title="Final Grade (G3) Distribution",
            labels={"x": "Grade (0–20)", "y": "Count"},
            color_discrete_sequence=["#667eea"],
        )
        # We also removed the quotes around x=9.5 so it is a float, not a string
        fig_g3.add_vline(x=9.5, line_dash="dash", line_color="red",
                         annotation_text="Fail threshold", annotation_position="top right")
        fig_g3.update_layout(height=300, margin=dict(t=40, b=10, l=10, r=10))
        st.plotly_chart(fig_g3, use_container_width=True)

    with st.expander("📖 Why Random Forest?"):
        st.markdown("""
        | Criterion | Reason |
        | :--- | :--- |
        | **Handles mixed data** | Excellent with numeric (absences) and categorical (lifestyle) features. |
        | **Feature Importance** | Natively calculates which variables drive the risk predictions. |
        | **Robust to outliers** | Extreme absences or alcohol values won't easily skew the model. |
        | **Non-linear** | Captures complex interactions (e.g., High absences + Low support = Risk). |
        """)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🧠 Model Insights":
    st.title("🔑 Key Risk Drivers")
    st.write(
        "Global feature importance from the Random Forest model — how much each feature contributes "
        "to predictions **on average** across all students."
    )

    if model is None:
        st.error("Model not loaded.")
        st.stop()

    # --- 1. RANDOM FOREST IMPORTANCE (Using sleek progress bars) ---
    features = model.feature_names_in_
    importances = model.feature_importances_
    imp_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values(by='Importance', ascending=False)

    # Find the maximum importance score to scale against
    max_importance = imp_df['Importance'].max()
        
    for _, row in imp_df.iterrows():
        scaled_value = float(row["Importance"]) / max_importance
        safe_bar_value = min(max(scaled_value, 0.0), 1.0)
        st.progress(safe_bar_value, text=f"**{row['Feature']}** — importance: {row['Importance']:.3f}")

    st.divider()

    # --- 2. SHAP GLOBAL SUMMARY (Using sleek progress bars) ---
    if explainer is not None:
        st.subheader("SHAP Global Summary")
        st.caption(
            "Unlike raw importance, SHAP values account for feature interactions and are measured in "
            "the same units as the model output (risk probability). More reliable for understanding true impact."
        )
        st.info(
            "Run at least one prediction on the **Risk Predictor** page first — "
            "SHAP global summary requires sample data.",
            icon="ℹ️",
        )
        
        import joblib
        import shap
        import numpy as np

        try:
            # Load the background sample you saved from Colab
            X_sample = joblib.load('X_train_sample.pkl')
            
            # Calculate global SHAP values
            shap_vals_global = explainer.shap_values(X_sample)
            
            # --- BULLETPROOF SHAP EXTRACTION ---
            if isinstance(shap_vals_global, list):
                sv_global = shap_vals_global[1]  
            elif len(np.shape(shap_vals_global)) == 3:
                sv_global = shap_vals_global[:, :, 1]  
            else:
                sv_global = shap_vals_global

            # Calculate the mean absolute SHAP value per feature
            mean_abs = np.abs(sv_global).mean(axis=0)

            # Create a DataFrame to sort the values nicely
            global_shap_df = pd.DataFrame({
                "Feature": model.feature_names_in_,
                "Mean_SHAP": mean_abs
            }).sort_values(by="Mean_SHAP", ascending=False)

            # Find the maximum SHAP score to scale against
            max_shap = global_shap_df["Mean_SHAP"].max()

            # Render the SHAP values using the exact same progress bar style
            for _, row in global_shap_df.iterrows():
                scaled_shap = float(row["Mean_SHAP"]) / max_shap
                safe_shap_value = min(max(scaled_shap, 0.0), 1.0)
                st.progress(safe_shap_value, text=f"**{row['Feature']}** — mean impact: {row['Mean_SHAP']:.3f}")

        except FileNotFoundError:
            st.warning("⚠️ Could not find 'X_train_sample.pkl'. Please ensure it is saved in the same folder.")