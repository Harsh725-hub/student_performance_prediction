import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Page configuration
st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="centered")

st.title("🎓 Student Performance Prediction System")
st.write("Apne study hours aur previous marks enter karke predicted final score check karein.")

# 1. Dummy Dataset Create Karein (Aap yahan apna CSV load kar sakte hain: pd.read_csv('dataset.csv'))
@st.cache_data
def load_data():
    np.random.seed(42)
    n_samples = 300
    
    study_hours = np.random.uniform(1, 10, n_samples)
    attendance = np.random.uniform(50, 100, n_samples)
    previous_scores = np.random.uniform(40, 95, n_samples)
    sleep_hours = np.random.uniform(5, 9, n_samples)
    
    # Formula for generating realistic target score
    final_score = (study_hours * 4) + (attendance * 0.3) + (previous_scores * 0.4) + np.random.normal(0, 3, n_samples)
    final_score = np.clip(final_score, 0, 100) # Keep scores between 0 and 100

    df = pd.DataFrame({
        'Study_Hours': study_hours,
        'Attendance': attendance,
        'Previous_Score': previous_scores,
        'Sleep_Hours': sleep_hours,
        'Final_Score': final_score
    })
    return df

df = load_data()

# 2. Model Training
X = df[['Study_Hours', 'Attendance', 'Previous_Score', 'Sleep_Hours']]
y = df['Final_Score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 3. Streamlit Sidebar / UI Inputs
st.sidebar.header("📋 Student Details Input")

study_hours = st.sidebar.slider("Daily Study Hours", min_value=1.0, max_value=12.0, value=5.0, step=0.5)
attendance = st.sidebar.slider("Attendance Percentage (%)", min_value=40.0, max_value=100.0, value=75.0, step=1.0)
previous_score = st.sidebar.number_input("Previous Exam Score", min_value=0.0, max_value=100.0, value=65.0, step=1.0)
sleep_hours = st.sidebar.slider("Sleep Hours", min_value=4.0, max_value=10.0, value=7.0, step=0.5)

# 4. Prediction Logic
if st.button("🚀 Predict Final Score"):
    input_data = pd.DataFrame([[study_hours, attendance, previous_score, sleep_hours]],
                              columns=['Study_Hours', 'Attendance', 'Previous_Score', 'Sleep_Hours'])
    
    prediction = model.predict(input_data)[0]
    
    st.markdown("---")
    st.subheader("🎯 Prediction Result")
    st.success(f"**Predicted Final Score:** `{prediction:.2f} / 100`")
    
    # Simple Feedback Mechanism
    if prediction >= 75:
        st.balloons()
        st.info("🌟 Excellent Performance! Keep it up!")
    elif prediction >= 50:
        st.warning("📈 Good effort, but increasing study hours can boost the score further.")
    else:
        st.error("⚠️ Needs Improvement! Focus more on study hours and attendance.")

# Model Performance Metrics Show Karein (Optional)
with st.expander("📊 View Model Accuracy Metrics"):
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    col1, col2 = st.columns(2)
    col1.metric("Mean Absolute Error (MAE)", f"{mae:.2f}")
    col2.metric("R² Score Accuracy", f"{r2*100:.1f}%")