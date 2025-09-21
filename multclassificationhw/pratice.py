# train_mnist_model.py
import numpy as np
import pickle
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_openml

# Load MNIST from openml
print("Downloading MNIST...")
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)

# Normalize to 0-255 range (already done)
X = X / 255.0  # Scale to 0-1 for better learning
y = y.astype(int)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=27)

# Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train classifier
clf = SGDClassifier(loss="log_loss", max_iter=1000, tol=1e-3, random_state=27)
clf.fit(X_train_scaled, y_train)

# Save model and scaler
with open("mnist_model.pkl", "wb") as f:
    pickle.dump(clf, f)
with open("mnist_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Evaluate
y_pred = clf.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
