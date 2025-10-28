import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from catboost import CatBoostClassifier
import pickle
import os

# Create 'pickle' folder if not exists
os.makedirs("pickle", exist_ok=True)

# Load dataset
data = pd.read_csv("phishing.csv")

# Separate features and label
X = data.drop(['class'], axis=1)
y = data['class']

# Convert labels from (-1, 1) to (0, 1)
y = y.replace(-1, 0)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from catboost import CatBoostClassifier

model = CatBoostClassifier(
    iterations=100,
    learning_rate=0.1,
    depth=6,
    verbose=False
)

model.fit(X, y)

# Train model
model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f" Model trained successfully! Accuracy: {accuracy*100:.2f}%")

# Save trained model as pickle
with open("pickle/model.pkl", "wb") as file:
    pickle.dump(model, file)

print(" Model saved to pickle/model.pkl")
