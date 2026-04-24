# python -m streamlit run app.py
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_title="Student Risk Predictor", page_icon="🎓", layout="wide", initial_sidebar_state="expanded")

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        color: white;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .metric-card h2 { margin: 0; font-size: 2rem; }
    .metric-card p  { margin: 0; opacity: 0.85; font-size: 0.9rem; }
    .risk-high   { background: linear-gradient(135deg,#e74c3c,#c0392b) !important; }
    .risk-safe   { background: linear-gradient(135deg,#27ae60,#229954) !important; }
    .section-header {
        font-size: 1.4rem;
        font-weight: 600;
        border-left: 4px solid #667eea;
        padding-left: 0.8rem;
        margin: 1.5rem 0 1rem 0;
    }
    .stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    try:
        return joblib.load('student_risk_model_ui.pkl')
    except FileNotFoundError:
        return None

model = load_model()

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3135/3135810.png", width=50) 
st.sidebar.title("Student Performance Risk Predictor")

page = st.sidebar.radio("Navigation:", ["🏠 Project Overview", "🔮 Risk Predictor",  "🧠 Model Insights"])
st.sidebar.divider()
st.sidebar.markdown("### Final Project\nDeveloped by: **Bukola A**")



# ==========================================
# PAGE 1: RISK PREDICTOR
# ==========================================
if page == "🔮 Risk Predictor":
    st.title("🎓 Student Risk Prediction System")
    st.write("Adjust the parameters below to analyze a student's risk profile.")

    
    if model is None:
        st.error("🚨 Model not found! Ensure 'student_risk_model_ui.pkl' is in the project folder.")
        st.stop()

    st.markdown('<div class="section-header"> 📚 Academic Information</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)
    with col1:
        G1 = st.slider("Period 1 Grade (G1)", 0, 20, 10)
        G2 = st.slider("Period 2 Grade (G2)", 0, 20, 10)
        # studytime = st.selectbox("Weekly Study Time", options=[1, 2, 3, 4], index=1, help="1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h")
        higher = st.selectbox("Wants Higher Education", options=["yes", "no"], index=0)
    with col2:
        studytime = st.selectbox("Weekly Study Time", [1,2,3,4],
                                     format_func=lambda x: {1:"<2 hrs",2:"2–5 hrs",3:"5–10 hrs",4:">10 hrs"}[x])
        absences = st.slider("Number of Absences", 0, 93, 4)
        failures = st.selectbox("Past Class Failures", options=[0, 1, 2, 3, 4], index=0)
       
    with col3:
        paid = st.selectbox("Extra Paid Classes", options=["yes", "no"], index=1)
        activities = st.selectbox("Extra-Curricular Activities", options=["yes", "no"], index=0)
       
    st.divider()

    st.markdown('<div class="section-header">👨‍👩‍👧 Family & Personal Information</div>', unsafe_allow_html=True)
    col4, col5, col6 = st.columns(3)
    with col4:
        age = st.slider("Student Age", 15, 22, 16)
        health = st.slider("Current Health Status (1-5)", 1, 5, 5, help="1: Very Poor - 5: Very Good")
        
        
    with col5:
        sex = st.selectbox("Sex", options=["F", "M"])
        internet = st.selectbox("Internet at Home", options=["yes", "no"], index=0)
       
    with col6:
        romantic = st.selectbox("In a Romantic Relationship", options=["yes", "no"], index=1)
        Pstatus = st.selectbox("Parents Cohabitation", options=["Together", "Apart"], index=0)

    st.divider()

    st.markdown('<div class="section-header">🎉 Lifestyle</div>', unsafe_allow_html=True)
    col7, col8 = st.columns(2)
    with col7:
        goout = st.slider("Going Out Frequency (1–5)", 1, 5, 3, help="1: Very Low - 5: Very High")
        Walc  = st.slider("Weekend Alcohol (1=Low, 5=High)", 1, 5, 1, help="1: Very Low - 5: Very High")
       
    with col8:
        Dalc = st.slider("Workday Alcohol (1=Low, 5=High)", 1, 5, 1, help="1: Very Low - 5: Very High")
        freetime = st.slider("Free Time After School (1-5)", 1, 5, 3, help="1: Very Low - 5: Very High")

    # Convert UI inputs to match the model's 1/0 expectations
    input_data = {
        'G1': G1, 'G2': G2, 'absences': absences, 'failures': failures, 'age': age,
        'goout': goout, 'Walc': Walc, 'Dalc': Dalc, 'freetime': freetime, 'studytime': studytime, 'health': health,
        'sex': 1 if sex == "M" else 0,
        'internet': 1 if internet == "yes" else 0,
        'higher': 1 if higher == "yes" else 0,
        'Pstatus': 1 if Pstatus == "Together" else 0,
        'paid': 1 if paid == "yes" else 0,
        'activities': 1 if activities == "yes" else 0,
        'romantic': 1 if romantic == "yes" else 0
    }
    input_df = pd.DataFrame([input_data])
    input_df = input_df[model.feature_names_in_]

    st.divider()

    # --- PREDICTION GAUGE ---
    prediction_proba = model.predict_proba(input_df)
    risk_score = prediction_proba[0][1] * 100 

    st.markdown('<div class="section-header">📋 Prediction Result</div>', unsafe_allow_html=True)

    res_col1, res_col2 = st.columns([1, 1])
    with res_col1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=risk_score,
            number={'suffix': "%", 'font': {'size': 50}},
            title={'text': "At-Risk Score", 'font': {'size': 24}},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "rgba(0,0,0,0)"},
                'steps': [
                    {'range': [0, 30], 'color': "#2ECC71"},
                    {'range': [30, 60], 'color': "#F1C40F"},
                    {'range': [60, 100], 'color': "#E74C3C"}
                ],
                'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': risk_score}
            }
        ))
        fig.update_layout(height=350, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with res_col2:
        
        if risk_score >= 50:
            if risk_score >= 50 and risk_score < 70:
                st.error("🚨 **HIGH RISK**")
                st.markdown("#### Recommended Interventions:")
            else:
                st.error("🚨 **CRITICAL RISK**")
                st.markdown("Immediate intervention required. This student is at very high risk of academic failure.")
            if absences > 10: st.markdown("""
            🔹 **Attendance:** 
            - 📞 Contact parents/guardians to discuss attendance issues
            - 📅 Schedule regular check-ins with the student to monitor attendance
""")
            if G2 < 10: st.markdown("""
            🔹 **Academics:** 
            - 📅 Schedule a meeting with the student's teacher or counselor
            - 📚 Enroll in extra tutoring or academic support sessions
            """)
                
            if Walc >= 4 or Dalc >= 4: st.markdown("""
            🔹 **Lifestyle:**
            - 🚫 Discuss the impact of alcohol on academic performance
            """)
           
            if goout >= 4: st.markdown("""
            🔹 **Social Habits:**
            - 🚫 Discuss the impact of excessive social activities on academic performance
            """)
            if romantic == "yes": st.markdown("""
            🔹 **Emotional Support:**
            - 🤝 Provide counseling or support group resources
            """)
            if health <= 3: st.markdown("""
            🔹 **Health:**
            - 🏥 Encourage the student to seek medical attention if needed
            """)
            if studytime <= 2: st.markdown("""
            🔹 **Study Habits:**
            - 📚 Encourage the student to increase time spent studying
            """)
           
            if internet == "no": st.markdown("""
            🔹 **Resources:**
            - 🌐 Contact parents/guardians to discuss the need for internet in learning
            """)
            if higher == "no": st.markdown("""
            🔹 **Motivation:**
            - 📚 Discuss the importance of pursuing higher education
            """)
            if Pstatus == "Apart": st.markdown("""
            🔹 **Family Support:**
            - 🤝 Provide counseling or support group resources
            """)
                
          
                
        elif risk_score >= 30 and risk_score < 50:
            st.warning("⚠️ **MODERATE RISK**")
            st.markdown("This student shows some risk factors. Consider monitoring and providing support as needed.")
            st.markdown("#### Recommended Interventions:")
            if absences > 5: st.markdown("""
            🔹 **Attendance:**
            - 📅 Schedule regular check-ins with the student to monitor attendance
            """)
            if G2 < 10: st.markdown("""
            🔹 **Academics:**
            - 📅 Schedule a meeting with the student's teacher or counselor
            """)
            if Walc >= 4 or Dalc >= 4: st.markdown("""
            🔹 **Lifestyle:**
            - 🚫 Discuss the impact of alcohol on academic performance
            """)
          
            if goout >= 4: st.markdown("""
            🔹 **Social Habits:**
            - 🚫 Discuss the impact of excessive social activities on academic performance
            """)
            if romantic == "yes": st.markdown("""
            🔹 **Emotional Support:**
            - 🤝 Provide counseling or support group resources
            """)
            if health <= 3: st.markdown("""
            🔹 **Health:**
            - 🏥 Encourage the student to seek medical attention if needed
            """)
            if studytime <= 2: st.markdown("""
            🔹 **Study Habits:**
            - 📚 Encourage the student to increase time spent studying
            """)

          
        else:
            st.success("✅ **ON TRACK**")
            st.markdown("#### **Keep It Up!**")
            st.markdown("""
            🔹 **Maintenance:** 
            - 👌 Continue current study habits.""")
            if absences > 5: st.markdown("""
            🔹 **Attendance:**
            - 📅 Schedule regular check-ins with the student to monitor attendance
            """)
            if activities == "no": st.markdown("""
            🔹 **Engagement:**
            - 📚 Encourage participation in extracurricular activities
            """)
            if Walc >= 4 or Dalc >= 4: st.markdown("""
            🔹 **Lifestyle:**
            - 🚫 Discuss the impact of alcohol on academic performance
            """)
                                    

# ==========================================
# PAGE 2: OVERVIEW
# ==========================================
elif page == "🏠 Project Overview":
    st.title("🎓 Student Performance Prediction System")
    st.markdown("<p style='text-align: center; color: gray;'>Predicting At-Risk Students Using Historical Academic & Lifestyle Data</p>", unsafe_allow_html=True)
    st.write("")

    # KPI Metric Cards using custom HTML

    col1, col2, col3, col4 = st.columns(4)
    card_style = """
        <div style="background-color: {bgcolor}; padding: 20px; border-radius: 10px; 
                    text-align: center; color: white; margin-bottom: 20px;">
            <h2 style="margin:0; font-size: 36px;">{value}</h2>
            <p style="margin:0; font-size: 14px;">{title}</p>
        </div>
    """

    with col1:
        st.markdown(f'<div class="metric-card"><h2>395</h2><p>Total Students</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown(f'<div class="metric-card risk-high"><h2>130</h2><p>⚠️ At-Risk Students</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown(f'<div class="metric-card risk-safe"><h2>265</h2><p>✅ Safe Students</p></div>', unsafe_allow_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><h2>10.4</h2><p>Avg Final Grade (G3)</p></div>', unsafe_allow_html=True)

    st.divider()

    # Split Information Section
    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.subheader("Problem Statement")
        st.write("Early identification of at-risk students allows educators to intervene **before** it is too late. This system uses **historical student data** to:")
        st.markdown("- 🎯 **Predict** whether a student will pass or fail.")
        st.markdown("- ⚠️ **Flag** at-risk students needing intervention.")
        st.markdown("- 📈 **Rank** the most important contributing factors.")

    with info_col2:
        st.subheader("Dataset Overview")
        st.write("**Source:** UCI Machine Learning Repository")
        
        # Markdown table for dataset stats
        st.markdown("""
        | Property | Value |
        | :--- | :--- |
        | **Target** | At-Risk (G3 < 10) |
        | **Model** | Random Forest |
        | **Accuracy** | ~92.0% |
        """)

    st.write("")
    with st.expander("📖 Why Random Forest?"):
        st.markdown("""
        | Criterion | Reason |
        | :--- | :--- |
        | **Handles mixed data** | Excellent with numeric (absences) and categorical (lifestyle) features. |
        | **Feature Importance** | Natively calculates which variables drive the risk predictions. |
        | **Robust to outliers** | Extreme absences or alcohol values won't easily skew the model. |
        | **Non-linear** | Captures complex interactions (e.g., High absences + Low support = Risk). |
        """)
# ==========================================
# PAGE 3: MODEL INSIGHTS
# ==========================================
elif page == "🧠 Model Insights":
    st.title("🔑 Key Risk Drivers (Model-Wide)")
    st.write("This chart illustrates the global 'Feature Importance' assigned by the Random Forest algorithm. It shows which factors hold the most weight when predicting student failure.")
    
    if model:
        # Extract features and sort them
        features = model.feature_names_in_
        importances = model.feature_importances_
        imp_df = pd.DataFrame({'Feature': features, 'Importance': importances}).sort_values(by='Importance', ascending=False)

        top10 = imp_df.head(18)
        
        # 1. Find the maximum importance score in the top 10
        max_importance = top10['Importance'].max()
        
        for _, row in top10.iterrows():
            # 2. Divide by the max to scale everything between 0.0 and 1.0
            # The #1 feature will always be exactly 1.0 (a full bar)
            scaled_value = float(row["Importance"]) / max_importance
            
            # 3. Bulletproof safety net: Ensure it absolutely cannot exceed 1.0 or drop below 0.0
            safe_bar_value = min(max(scaled_value, 0.0), 1.0)
            
            # 4. Render the progress bar safely while displaying the actual raw importance score in the text
            st.progress(safe_bar_value, text=f"**{row['Feature']}** — importance: {row['Importance']:.3f}")

 
