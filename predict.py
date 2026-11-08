
import cv2
import numpy as np
import pickle
import os

# Load trained classifier
with open("face_model.pkl", "rb") as file:
    model = pickle.load(file)

with open("label_encoder.pkl", "rb") as file:
    encoder = pickle.load(file)

# Load pretrained face models
detector = cv2.FaceDetectorYN_create(
    "models/face_detection_yunet_2023mar.onnx",
    "",
    (320, 320),
    0.8,
    0.3,
    5000
)

recognizer = cv2.FaceRecognizerSF_create(
    "models/face_recognition_sface_2021dec.onnx",
    ""
)

# Select a new image
image_path = "test.jpg"

image = cv2.imread(image_path)

if image is None:
    print("Error: Image not found!")
    exit()

height, width = image.shape[:2]
detector.setInputSize((width, height))

# Detect face
_, faces = detector.detect(image)

if faces is None or len(faces) == 0:
    print("No face detected!")
    exit()

# Select largest face
face = max(faces, key=lambda f: f[2] * f[3])

# Align and extract features
aligned_face = recognizer.alignCrop(image, face)
features = recognizer.feature(aligned_face)

# Predict identity
probabilities = model.predict_proba(features)

best_index = np.argmax(probabilities[0])
confidence = probabilities[0][best_index]

if confidence >= 0.60:
    name = encoder.inverse_transform([best_index])[0]
else:
    name = "Unknown"

print("--------------------------------")
print("FACE RECOGNITION RESULT")
print("Predicted identity:", name)
print("Confidence:", round(confidence * 100, 2), "%")
print("--------------------------------")

# Display result
x, y, w, h = map(int, face[:4])

color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)

cv2.putText(
    image,
    name,
    (x, max(y-10, 20)),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.8,
    color,
    2
)

cv2.imshow("Face Recognition", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
