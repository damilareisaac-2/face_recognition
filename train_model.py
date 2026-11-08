import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
# Load extracted facial features
data = np.load("face_features.npz")
X = data["features"]
y = data["labels"]
# Convert names into numerical labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)
# Create and train classifier
model = make_pipeline(
    StandardScaler(),
    SVC(kernel="linear", probability=True)
)
model.fit(X_train, y_train)
# Evaluate model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("MODEL TRAINING COMPLETED")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=encoder.classes_
))
# Save model and label encoder
with open("face_model.pkl", "wb") as file:
   pickle.dump(model, file)
with open("label_encoder.pkl", "wb") as file:
   pickle.dump(encoder, file)
print("\nModel saved successfully!")