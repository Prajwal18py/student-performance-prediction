"""
app.py  —  Student Exam Performance Prediction
Streamlit dashboard with 4 pages:
  1. Predict Single Student
  2. Batch Predict (CSV upload)
  3. Model Results & Charts
  4. About

Run: streamlit run app.py
"""

import os
import io
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from PIL import Image

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stSidebar"] { background-color: #0f3460; }
    [data-testid="stSidebar"] * { color: white !important; }
    [data-testid="stSidebar"] .stRadio label { color: white !important; }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px 24px;
        border-left: 5px solid #0f3460;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        margin-bottom: 10px;
    }
    .metric-value { font-size: 2.2rem; font-weight: 800; color: #0f3460; margin: 0; }
    .metric-label { font-size: 0.85rem; color: #607080; margin: 0; }
    .result-pass    { background:#dcfce7; border-left:6px solid #22c55e; border-radius:12px; padding:24px; }
    .result-atrisk  { background:#fef9c3; border-left:6px solid #f59e0b; border-radius:12px; padding:24px; }
    .result-fail    { background:#fee2e2; border-left:6px solid #ef4444; border-radius:12px; padding:24px; }
    .result-title   { font-size:2rem; font-weight:800; margin:0; }
    .result-sub     { font-size:1rem; margin-top:6px; color:#374151; }
    .section-header {
        font-size: 1.3rem; font-weight: 700; color: #0f3460;
        border-left: 4px solid #e94560; padding-left: 10px;
        margin-bottom: 16px;
    }
    div[data-testid="stForm"] { background: #f8fafc; border-radius: 12px; padding: 24px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL ARTIFACTS
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    base = "models"
    return {
        "model":      joblib.load(f"{base}/best_model.pkl"),
        "rf":         joblib.load(f"{base}/random_forest.pkl"),
        "scaler":     joblib.load(f"{base}/scaler.pkl"),
        "le_gender":  joblib.load(f"{base}/le_gender.pkl"),
        "le_dept":    joblib.load(f"{base}/le_dept.pkl"),
        "le_label":   joblib.load(f"{base}/le_label.pkl"),
        "features":   joblib.load(f"{base}/feature_names.pkl"),
        "metrics":    joblib.load(f"{base}/metrics.pkl"),
        "model_name": joblib.load(f"{base}/best_model_name.pkl"),
    }

arts = load_artifacts()
model     = arts["model"]
scaler    = arts["scaler"]
le_gender = arts["le_gender"]
le_dept   = arts["le_dept"]
le_label  = arts["le_label"]
FEATURES  = arts["features"]
METRICS   = arts["metrics"]
MODEL_NAME= arts["model_name"]

BASE_FEATURES = [
    "attendance_pct", "midterm_score", "assignments_submitted",
    "study_hours_per_day", "participation_score", "prev_gpa",
    "absences", "gender", "department",
]

LABEL_CONFIG = {
    "Pass":    {"emoji": "✅", "css": "result-pass",   "color": "#22c55e",
                "advice": "Great work! Keep attendance up and maintain consistent study habits."},
    "At-Risk": {"emoji": "⚠️", "css": "result-atrisk", "color": "#f59e0b",
                "advice": "Needs support. Consider extra tutoring, counseling, or parental involvement."},
    "Fail":    {"emoji": "❌", "css": "result-fail",   "color": "#ef4444",
                "advice": "Urgent action needed. Schedule an immediate counselor meeting."},
}

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def engineer(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["effort_score"]   = d["study_hours_per_day"]*0.5 + d["assignments_submitted"]*0.3 + d["participation_score"]*0.2
    d["risk_score"]     = (d["absences"]*0.6 - d["attendance_pct"]*0.04).clip(lower=0)
    d["academic_index"] = d["midterm_score"]/50*50 + d["prev_gpa"]/10*30 + d["attendance_pct"]/100*20
    d["low_attendance"] = (d["attendance_pct"] < 60).astype(int)
    d["high_absence"]   = (d["absences"] > 10).astype(int)
    return d

def preprocess_single(vals: dict) -> np.ndarray:
    df = pd.DataFrame([vals])
    df["gender"]     = le_gender.transform(df["gender"])
    df["department"] = le_dept.transform(df["department"])
    df = engineer(df)
    X  = df[FEATURES].values.astype(float)
    return scaler.transform(X)

def preprocess_batch(df_raw: pd.DataFrame) -> np.ndarray:
    df = df_raw.copy()
    df["gender"]     = le_gender.transform(df["gender"].str.strip())
    df["department"] = le_dept.transform(df["department"].str.strip())
    df = engineer(df)
    X  = df[FEATURES].values.astype(float)
    return scaler.transform(X)

def predict_one(X: np.ndarray):
    enc   = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    label = le_label.inverse_transform([enc])[0]
    conf  = round(float(proba.max()) * 100, 1)
    return label, conf

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Student Predictor")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🔍 Predict Student", "📂 Batch Predict", "📊 Model Results", "ℹ️ About"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown(f"**Model:** {MODEL_NAME}")
    st.markdown(f"**Accuracy:** {METRICS['accuracy']}%")
    st.markdown(f"**F1-Score:** {METRICS['f1']}%")
    st.markdown("---")
    st.caption("AICTE Internship · Capstone Project")

# ═════════════════════════════════════════════════════════════
# PAGE 1 — PREDICT SINGLE STUDENT
# ═════════════════════════════════════════════════════════════
if page == "🔍 Predict Student":
    st.markdown("# 🔍 Predict Student Performance")
    st.markdown("Fill in the student's details and click **Predict** to get an instant result.")
    st.markdown("---")

    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown('<p class="section-header">📋 Academic</p>', unsafe_allow_html=True)
            attendance  = st.slider("Attendance (%)",          0.0, 100.0, 75.0, 0.5)
            midterm     = st.slider("Mid-Term Score (/ 50)",   0.0,  50.0, 28.0, 0.5)
            assignments = st.slider("Assignments Submitted",   0,    10,    7)
            prev_gpa    = st.slider("Previous Semester GPA",   0.0,  10.0,  6.5, 0.1)

        with col2:
            st.markdown('<p class="section-header">📚 Habits</p>', unsafe_allow_html=True)
            study_hours   = st.slider("Study Hours / Day",      0.0, 12.0, 3.0, 0.5)
            participation = st.slider("Participation Score",    0.0, 10.0, 6.0, 0.5)
            absences      = st.slider("Number of Absences",     0,   30,   4)

        with col3:
            st.markdown('<p class="section-header">👤 Profile</p>', unsafe_allow_html=True)
            gender     = st.selectbox("Gender",     list(le_gender.classes_))
            department = st.selectbox("Department", list(le_dept.classes_))

            st.markdown("#### Label Guide")
            st.success("✅ Pass  — Score ≥ 60%")
            st.warning("⚠️ At-Risk — Score 40–59%")
            st.error("❌ Fail  — Score < 40%")

        submitted = st.form_submit_button("🔍 Predict Performance")

    if submitted:
        vals = {
            "attendance_pct": attendance, "midterm_score": midterm,
            "assignments_submitted": assignments, "study_hours_per_day": study_hours,
            "participation_score": participation, "prev_gpa": prev_gpa,
            "absences": absences, "gender": gender, "department": department,
        }
        X     = preprocess_single(vals)
        label, conf = predict_one(X)
        cfg   = LABEL_CONFIG[label]

        st.markdown("---")
        st.markdown("### Prediction Result")

        rc1, rc2 = st.columns([1, 1])
        with rc1:
            st.markdown(f"""
            <div class="{cfg['css']}">
                <p class="result-title">{cfg['emoji']} {label}</p>
                <p class="result-sub">Confidence: <strong>{conf}%</strong></p>
                <p class="result-sub" style="margin-top:12px;">{cfg['advice']}</p>
            </div>
            """, unsafe_allow_html=True)

        with rc2:
            # Mini gauge chart
            fig, ax = plt.subplots(figsize=(5, 3))
            proba = model.predict_proba(X)[0]
            cats  = list(le_label.classes_)
            colors_bar = ["#f59e0b", "#ef4444", "#22c55e"]
            bars = ax.barh(cats, [p*100 for p in proba],
                           color=colors_bar, edgecolor="white", height=0.5)
            ax.set_xlim(0, 100)
            ax.set_xlabel("Probability (%)", fontsize=10)
            ax.set_title("Class Probabilities", fontsize=12, fontweight="bold")
            for b, p in zip(bars, proba):
                ax.text(b.get_width()+1, b.get_y()+b.get_height()/2,
                        f"{p*100:.1f}%", va="center", fontsize=10, fontweight="bold")
            ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # Summary table
        st.markdown("#### Input Summary")
        summary = pd.DataFrame({
            "Feature": ["Attendance","Mid-Term","Assignments","Study Hours",
                        "Participation","Prev GPA","Absences","Gender","Department"],
            "Value":   [f"{attendance}%", f"{midterm}/50", f"{assignments}/10",
                        f"{study_hours} hrs", f"{participation}/10", f"{prev_gpa}/10",
                        str(absences), gender, department],
        })
        st.dataframe(summary, width='stretch', hide_index=True)

# ═════════════════════════════════════════════════════════════
# PAGE 2 — BATCH PREDICT
# ═════════════════════════════════════════════════════════════
elif page == "📂 Batch Predict":
    st.markdown("# 📂 Batch Prediction")
    st.markdown("Upload a CSV file with student records to predict all at once.")
    st.markdown("---")

    # Template download
    template = pd.DataFrame([{
        "attendance_pct": 78.0, "midterm_score": 32.0, "assignments_submitted": 8,
        "study_hours_per_day": 3.5, "participation_score": 7.0, "prev_gpa": 7.4,
        "absences": 3, "gender": "Male", "department": "CSE",
    }])

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown("**Required columns:**")
        st.code("attendance_pct | midterm_score | assignments_submitted | study_hours_per_day\nparticipation_score | prev_gpa | absences | gender | department")
    with col2:
        csv_template = template.to_csv(index=False).encode()
        st.download_button("📥 Download Template CSV", csv_template,
                           "template.csv", "text/csv")

    uploaded = st.file_uploader("Upload your student CSV", type=["csv"])

    if uploaded:
        try:
            df_raw = pd.read_csv(uploaded)
            missing = [c for c in BASE_FEATURES if c not in df_raw.columns]
            if missing:
                st.error(f"Missing columns: {missing}")
            else:
                X_batch = preprocess_batch(df_raw)
                preds   = le_label.inverse_transform(model.predict(X_batch))
                probas  = model.predict_proba(X_batch)
                confs   = [round(float(p.max())*100, 1) for p in probas]

                df_out = df_raw[BASE_FEATURES].copy()
                df_out["Prediction"]   = preds
                df_out["Confidence_%"] = confs

                # Summary
                counts = pd.Series(preds).value_counts()
                total  = len(preds)
                st.markdown("### Summary")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Students", total)
                m2.metric("✅ Pass",    counts.get("Pass",0))
                m3.metric("⚠️ At-Risk", counts.get("At-Risk",0))
                m4.metric("❌ Fail",    counts.get("Fail",0))

                # Pie chart
                fig, ax = plt.subplots(figsize=(5, 4))
                labels_pie = list(counts.index)
                color_map  = {"Pass":"#22c55e","At-Risk":"#f59e0b","Fail":"#ef4444"}
                colors_pie = [color_map.get(l,"#999") for l in labels_pie]
                ax.pie(counts.values, labels=labels_pie, colors=colors_pie,
                       autopct="%1.1f%%", startangle=90,
                       textprops={"fontsize":12,"fontweight":"bold"})
                ax.set_title("Prediction Distribution", fontsize=13, fontweight="bold")
                plt.tight_layout()
                c1, c2 = st.columns([1, 2])
                with c1:
                    st.pyplot(fig)
                    plt.close()
                with c2:
                    st.markdown("### Results Preview")
                    st.dataframe(df_out.head(20), width='stretch', hide_index=True)

                # Download
                csv_out = df_out.to_csv(index=False).encode()
                st.download_button("📥 Download Full Results CSV", csv_out,
                                   "predictions.csv", "text/csv")

        except Exception as e:
            st.error(f"Error: {e}")

# ═════════════════════════════════════════════════════════════
# PAGE 3 — MODEL RESULTS
# ═════════════════════════════════════════════════════════════
elif page == "📊 Model Results":
    st.markdown("# 📊 Model Results & Evaluation")
    st.markdown("---")

    # Metrics row
    st.markdown("### Performance Metrics — Best Model")
    st.caption(f"Model: **{MODEL_NAME}**")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy",  f"{METRICS['accuracy']}%")
    m2.metric("Precision", f"{METRICS['precision']}%")
    m3.metric("Recall",    f"{METRICS['recall']}%")
    m4.metric("F1-Score",  f"{METRICS['f1']}%")
    m5.metric("10-Fold CV", f"{METRICS['cv_mean']}% ±{METRICS['cv_std']}%")

    st.markdown("---")

    # Show charts from outputs/
    chart_files = {
        "Confusion Matrix":      "outputs/confusion_matrix.png",
        "Feature Importance":    "outputs/feature_importance.png",
        "Model Comparison":      "outputs/model_comparison.png",
        "Class Distribution":    "outputs/class_distribution.png",
    }

    row1 = st.columns(2)
    row2 = st.columns(2)
    all_cols = row1 + row2

    for col, (title, path) in zip(all_cols, chart_files.items()):
        with col:
            st.markdown(f"**{title}**")
            if os.path.exists(path):
                img = Image.open(path)
                st.image(img, use_column_width=True)
            else:
                st.warning(f"Chart not found. Run train_model.py first.")

    st.markdown("---")
    st.markdown("### Model Comparison Summary")
    comp_df = pd.DataFrame({
        "Model":    ["Random Forest","Gradient Boosting","Logistic Regression"],
        "Accuracy": [f"{METRICS['rf_acc']}%", f"{METRICS['gb_acc']}%", f"{METRICS['lr_acc']}%"],
        "Selected": ["" , "🏆 Best" if MODEL_NAME=="Gradient Boosting" else "",
                     "🏆 Best" if MODEL_NAME=="Logistic Regression" else ""],
    })
    st.dataframe(comp_df, width='stretch', hide_index=True)

# ═════════════════════════════════════════════════════════════
# PAGE 4 — ABOUT
# ═════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown("# ℹ️ About This Project")
    st.markdown("---")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 🎯 Objective")
        st.markdown("""
        Predict student exam performance (Pass / At-Risk / Fail) weeks
        before the final exam using academic and behavioral data —
        enabling early, targeted intervention.
        """)

        st.markdown("### 📊 Input Features")
        features_df = pd.DataFrame({
            "Feature": ["Attendance %", "Mid-Term Score", "Assignments Submitted",
                        "Study Hours/Day", "Participation Score", "Previous GPA",
                        "Absences", "Gender", "Department"],
            "Range":   ["0–100", "0–50", "0–10", "0–12 hrs", "0–10",
                        "0–10", "0–30", "Male/Female/Other", "CSE/ECE/MECH/CIVIL/IT"],
        })
        st.dataframe(features_df, width='stretch', hide_index=True)

    with c2:
        st.markdown("### 🛠 Tech Stack")
        tech_df = pd.DataFrame({
            "Component": ["Language","ML Library","UI Framework",
                          "Visualization","Model Persistence"],
            "Technology": ["Python 3.9+","Scikit-learn","Streamlit",
                           "Matplotlib, Seaborn","Joblib"],
        })
        st.dataframe(tech_df, width='stretch', hide_index=True)

        st.markdown("### 🏷 Output Labels")
        st.success("✅ **Pass** — Predicted final score ≥ 60%")
        st.warning("⚠️ **At-Risk** — Predicted score 40–59%")
        st.error("❌ **Fail** — Predicted score < 40%")

        st.markdown("### 📁 Project Structure")
        st.code("""
student_performance_project/
├── generate_dataset.py  # Create dataset
├── train_model.py       # Train & evaluate
├── app.py               # This Streamlit app
├── data/students.csv
├── models/              # Saved model files
├── outputs/             # Result charts
└── requirements.txt
        """)