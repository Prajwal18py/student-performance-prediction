# Student Exam Performance Prediction System
### AICTE Internship — Capstone Project

Predicts whether a student will **Pass**, be **At-Risk**, or **Fail**
their final exam — weeks before it happens — using academic behavioral data.

---

## Results (Actual)

| Model               | Accuracy |
|---------------------|----------|
| Gradient Boosting   | **78.0%** ← Best |
| Random Forest       | 71.0%    |
| Logistic Regression | 67.3%    |

Best model F1-Score: **79.0%**  |  10-Fold CV: **75.1% ± 3.4%**

---

## Setup & Run

### Step 1 — Install packages
```bash
pip install -r requirements.txt
```

### Step 2 — Generate dataset
```bash
python generate_dataset.py
```

### Step 3 — Train the model
```bash
python train_model.py
```
Trains 3 models, picks the best, saves model files + 4 result charts.

### Step 4 — Launch Streamlit app
```bash
streamlit run app.py
```
Opens at **http://localhost:8501**

---

## Project Structure

```
student_performance_project/
│
├── generate_dataset.py     ← Step 1: creates data/students.csv
├── train_model.py          ← Step 2: trains models, saves outputs
├── app.py                  ← Step 3: Streamlit dashboard
│
├── data/
│   └── students.csv
│
├── models/                 ← auto-created by train_model.py
│   ├── best_model.pkl
│   ├── random_forest.pkl
│   ├── scaler.pkl
│   ├── le_gender.pkl
│   ├── le_dept.pkl
│   ├── le_label.pkl
│   ├── feature_names.pkl
│   ├── best_model_name.pkl
│   └── metrics.pkl
│
├── outputs/                ← charts auto-saved by train_model.py
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   └── class_distribution.png
│
├── PPT_SLIDE_TEXT.txt      ← copy-paste text for your PPT
├── requirements.txt
└── README.md
```

---

## App Pages

| Page | What it does |
|------|-------------|
| 🔍 Predict Student | Fill form → instant prediction with probability chart |
| 📂 Batch Predict   | Upload CSV → predictions for all students + download |
| 📊 Model Results   | View all metrics and 4 result charts |
| ℹ️ About           | Project info, tech stack, feature descriptions |

---

## Input Features

| Feature | Range |
|---------|-------|
| attendance_pct | 0–100 |
| midterm_score | 0–50 |
| assignments_submitted | 0–10 |
| study_hours_per_day | 0–12 |
| participation_score | 0–10 |
| prev_gpa | 0–10 |
| absences | 0–30 |
| gender | Male / Female / Other |
| department | CSE / ECE / MECH / CIVIL / IT |
