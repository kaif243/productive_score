import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="Productivity Intelligence Dashboard",
    layout="wide"
)

# Load model
model = pickle.load(open("models/model.pkl", "rb"))

# Styling
st.markdown("""
<style>
.main {
    background: linear-gradient(135deg, #1e3c72, #2a5298);
    color: white;
}
.block-container {
    padding-top: 2rem;
}
h1, h2, h3 {
    color: white;
}
.stButton>button {
    background-color: white;
    color: black;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
}
</style>
""", unsafe_allow_html=True)

st.title("📊 Daily Productivity Intelligence System")
st.write("Analyze how your daily time allocation impacts productivity.")

st.divider()

# Input Section
col1, col2 = st.columns(2)

with col1:
    sleep = st.slider("🛌 Sleep Hours", 0.0, 12.0, 7.0, 0.5)
    study = st.slider("📚 Study / Work Hours", 0.0, 12.0, 4.0, 0.5)
    phone = st.slider("📱 Phone / Social Media Hours", 0.0, 12.0, 3.0, 0.5)
    exercise = st.slider("🏃 Exercise Hours", 0.0, 5.0, 1.0, 0.5)
    leisure = st.slider("🎮 Leisure / Entertainment Hours", 0.0, 8.0, 2.0, 0.5)

total_hours = sleep + study + phone + exercise + leisure

with col2:
    st.subheader("⏱ Daily Time Distribution")

    fig, ax = plt.subplots()
    categories = ["Sleep", "Study", "Phone", "Exercise", "Leisure"]
    values = [sleep, study, phone, exercise, leisure]

    ax.bar(categories, values)
    ax.set_ylabel("Hours")
    ax.set_title("Daily Time Allocation")
    st.pyplot(fig)

st.divider()

# Validate 24-hour rule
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

        st.subheader("💡 Personalized Suggestions")

        if prediction >= 85:
            st.success("Excellent productivity level. Maintain this routine.")
        elif prediction >= 60:
            st.info("Good productivity. You can improve further.")
            if phone > 4:
                st.write("• Reduce social media usage.")
            if sleep < 7:
                st.write("• Improve sleep quality and duration.")
            if study < 5:
                st.write("• Increase focused study/work time.")
            if exercise < 1:
                st.write("• Add at least 30–60 minutes of exercise.")
        else:
            st.warning("Productivity is below optimal level.")
            st.write("Recommended Improvements:")
            st.write("• Limit phone and leisure time.")
            st.write("• Increase study/work hours.")
            st.write("• Maintain 7–8 hours sleep.")
            st.write("• Include regular physical activity.")