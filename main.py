import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt

# ------------------------
# Load dataset
# ------------------------
df = pd.read_csv("data/internship_data.csv")

print("\nDataset Preview:")
print(df.head())

# ------------------------
# Split features & target
# ------------------------
X = df.drop("category", axis=1)
y = df["category"]

# Convert categorical labels if needed (not required here but safe practice)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ------------------------
# Train model (UPGRADED)
# ------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------------
# Predictions
# ------------------------
y_pred = model.predict(X_test)

# ------------------------
# Evaluation
# ------------------------
accuracy = accuracy_score(y_test, y_pred)

print("\n========================")
print("MODEL PERFORMANCE")
print("========================")
print(f"Accuracy: {accuracy:.2f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ------------------------
# Feature Importance
# ------------------------
importances = model.feature_importances_
features = X.columns

plt.figure()
plt.bar(features, importances)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
