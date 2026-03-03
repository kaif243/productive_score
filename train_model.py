import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# Generate synthetic dataset
np.random.seed(42)

data_size = 500

sleep = np.random.uniform(4, 9, data_size)
study = np.random.uniform(1, 8, data_size)
phone = np.random.uniform(1, 8, data_size)
exercise = np.random.uniform(0, 2, data_size)

# Logical productivity formula
productivity = (
    (sleep * 5) +
    (study * 8) +
    (exercise * 6) -
    (phone * 6)
)

# Add randomness
productivity += np.random.normal(0, 5, data_size)

# Scale between 0–100
productivity = np.clip(productivity, 0, 100)

df = pd.DataFrame({
    "sleep_hours": sleep,
    "phone_hours": phone,
    "study_hours": study,
    "exercise_minutes": exercise,
    "productivity_score": productivity
})

# Save dataset (optional)
df.to_csv("data/productivity_data.csv", index=False)

X = df.drop("productivity_score", axis=1)
y = df["productivity_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=300, random_state=42)
model.fit(X_train, y_train)

with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained successfully!")
print("R2 Score:", model.score(X_test, y_test))