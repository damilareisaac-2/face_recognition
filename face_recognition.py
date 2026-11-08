import cv2
import os
import matplotlib.pyplot as plt

dataset_path = "faces"

face_detector = cv2.CascadeClassifier(
cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

for person in os.listdir(dataset_path):

    person_path = os.path.join(dataset_path, person)

    if os.path.isdir(person_path):

        images = os.listdir(person_path)

        image_path = os.path.join(person_path, images[0])

        img = cv2.imread(image_path)

        if img is None:
           continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(50, 50)
        )

        for (x, y, w, h) in faces:
            cv2.rectangle(
              img,
              (x, y),
              (x+w, y+h),
              (0, 255, 0),
              2
            )

        print(person, ":", len(faces), "face(s) detected")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        plt.imshow(img)
        plt.title(person)
        plt.axis("off")
        plt.show()