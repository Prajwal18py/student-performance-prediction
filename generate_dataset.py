"""
generate_dataset.py
Creates data/students.csv — 1500 student records with realistic correlations.
Run ONCE before training: python generate_dataset.py
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)
N = 1500

attendance    = np.clip(np.random.normal(72, 18, N), 10, 100)
midterm       = np.clip(np.random.normal(28, 10, N),  0,  50)
assignments   = np.clip(np.random.normal(7,  2,  N),  0,  10).astype(int)
study_hours   = np.clip(np.random.normal(3,  1.5,N),  0,  12)
participation = np.clip(np.random.normal(6,  2,  N),  0,  10)
prev_gpa      = np.clip(np.random.normal(6.5,1.5,N),  0,  10)
absences      = np.clip(np.random.poisson(4,  N),      0,  30)
gender        = np.random.choice(["Male","Female","Other"], N, p=[0.50,0.45,0.05])
department    = np.random.choice(["CSE","ECE","MECH","CIVIL","IT"], N)

# Weighted score drives label
score = (
    0.30 * (attendance / 10) +
    0.35 * (midterm    /  5) +
    0.10 * assignments +
    0.10 * study_hours +
    0.08 * prev_gpa    +
    0.07 * participation
) + np.random.normal(0, 0.6, N)

labels = np.where(score >= 6.2, "Pass",
         np.where(score >= 4.2, "At-Risk", "Fail"))

df = pd.DataFrame({
    "attendance_pct":        np.round(attendance, 1),
    "midterm_score":         np.round(midterm,    1),
    "assignments_submitted": assignments,
    "study_hours_per_day":   np.round(study_hours, 1),
    "participation_score":   np.round(participation, 1),
    "prev_gpa":              np.round(prev_gpa, 2),
    "absences":              absences,
    "gender":                gender,
    "department":            department,
    "performance":           labels,
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/students.csv", index=False)

counts = df["performance"].value_counts()
print("✅  Dataset saved → data/students.csv")
print(f"   Total   : {len(df)}")
print(f"   Pass    : {counts.get('Pass',0)}")
print(f"   At-Risk : {counts.get('At-Risk',0)}")
print(f"   Fail    : {counts.get('Fail',0)}")
