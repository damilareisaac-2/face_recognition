import cv2
import os
import numpy as np
# Folder locations
dataset_path = "faces"
models_path = "models"
detector_model = os.path.join(
models_path, "face_detection_yunet_2023mar.onnx"
)
recognition_model = os.path.join(
models_path, "face_recognition_sface_2021dec.onnx"
)
# Load pretrained models
detector = cv2.FaceDetectorYN_create(
   detector_model,
   "",
   (320, 320),
   0.8,
   0.3,
   5000
)
recognizer = cv2.FaceRecognizerSF_create(
   recognition_model,
   ""
)
features = []
labels = []
print("Starting feature extraction...\n")
# Process each person's folder
for person in sorted(os.listdir(dataset_path)):
     person_path = os.path.join(dataset_path, person)

     if not os.path.isdir(person_path):
        continue

     detected_count = 0
     skipped_count = 0

     for filename in os.listdir(person_path):

         if not filename.lower().endswith(
             (".jpg", ".jpeg", ".png", ".webp")
         ):
             continue

         image_path = os.path.join(person_path, filename)

         image = cv2.imread(image_path)

         if image is None:
           skipped_count += 1
           continue

         height, width = image.shape[:2]

         detector.setInputSize((width, height))

         _, faces = detector.detect(image)

         if faces is None or len(faces) == 0:
            skipped_count += 1
            continue

    # Select the largest detected face
         face = max(
            faces,
            key=lambda f: f[2] * f[3]
         )

    # Align and extract facial features
         aligned_face = recognizer.alignCrop(image, face)

         feature = recognizer.feature(aligned_face)

         features.append(feature.flatten())
         labels.append(person)

         detected_count += 1

     print(f"{person}:")
     print(f"  Faces processed: {detected_count}")
     print(f"  Images skipped: {skipped_count}\n")
# Save extracted features
features = np.array(features)
labels = np.array(labels)
np.savez(
    "face_features.npz",
     features=features,
     labels=labels
)
print("--------------------------------")
print("FEATURE EXTRACTION COMPLETED")
print("Total faces extracted:", len(features))
print("Total identities:", len(set(labels)))
print("Feature shape:", features.shape)
print("Saved as face_features.npz")