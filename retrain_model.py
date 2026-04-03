import pandas as pd
import numpy as np
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

# Load your data — adjust this path and file
df = pd.read_csv('mental_health.csv')  # <-- put your CSV filename here

# Example — these are your input columns:
X = df[['Age', 'Gender', 'Family_history']]  # 3 features

# Target column — change to your target column name
y = df['Treatment']  # or whatever your target column is

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train KNeighborsClassifier
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Save model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model trained and saved as model.pkl")
