import streamlit as st
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Productivity Intelligence Dashboard",
    layout="wide"
)

# ---------- TRAIN MODEL AUTOMATICALLY ----------

@st.cache_resource
def train_model():

    np.random.seed(42)
    data_size = 500

    sleep = np.random.uniform(4, 9, data_size)
    study = np.random.uniform(1, 8, data_size)
    phone = np.random.uniform(1, 8, data_size)
    exercise = np.random.uniform(0, 2, data_size)

    productivity = (
        (sleep * 5) +
        (study * 8) +
        (exercise * 6) -
        (phone * 6)
    )

    productivity += np.random.normal(0, 5, data_size)
    productivity = np.clip(productivity, 0, 100)

    df = pd.DataFrame({
        "sleep": sleep,
        "phone": phone,
        "study": study,
        "exercise": exercise,
        "productivity": productivity
    })

    X = df[["sleep", "phone", "study", "exercise"]]
    y = df["productivity"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    model.fit(X_train, y_train)

    return model

model = train_model()

# ---------- UI ----------

st.title("📊 Daily Productivity Intelligence System")
st.write("Analyze how your daily time allocation impacts productivity.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    sleep = st.slider("🛌 Sleep Hours", 0.0, 12.0, 7.0, 0.5)
    study = st.slider("📚 Study / Work Hours", 0.0, 12.0, 4.0, 0.5)
    phone = st.slider("📱 Phone / Social Media Hours", 0.0, 12.0, 3.0, 0.5)
    exercise = st.slider("🏃 Exercise Hours", 0.0, 5.0, 1.0, 0.5)
    leisure = st.slider("🎮 Leisure Hours", 0.0, 8.0, 2.0, 0.5)

total_hours = sleep + study + phone + exercise + leisure

with col2:
    st.subheader("⏱ Daily Time Allocation")

    fig, ax = plt.subplots()
    categories = ["Sleep", "Study", "Phone", "Exercise", "Leisure"]
    values = [sleep, study, phone, exercise, leisure]

    ax.bar(categories, values)
    ax.set_ylabel("Hours")
    st.pyplot(fig)

st.divider()

if total_hours > 24:
    st.error(f"⚠️ Total hours exceed 24! Current total: {total_hours} hours")
else:
    if st.button("Analyze Productivity"):

        input_data = np.array([[sleep, phone, study, exercise]])
        prediction = model.predict(input_data)[0]
        prediction = round(prediction, 2)

        st.subheader("📈 Productivity Score")
        st.progress(int(prediction))
        st.success(f"Predicted Productivity Score: {prediction} / 100")

        st.subheader("💡 Suggestions")

        if prediction >= 85:
            st.success("Excellent productivity level. Maintain this routine.")
        elif prediction >= 60:
            st.info("Good productivity. Small improvements can push you higher.")
            if phone > 4:
                st.write("• Reduce phone usage.")
            if sleep < 7:
                st.write("• Improve sleep duration.")
            if study < 5:
                st.write("• Increase focused study/work time.")
        else:
            st.warning("Productivity is below optimal level.")
            st.write("• Reduce distractions.")
            st.write("• Improve sleep consistency.")
            st.write("• Increase study/work hours.")
            st.write("• Add regular exercise.")
