import os
import cv2
import matplotlib.pyplot as plt

dataset_path = "faces"

for person in os.listdir(dataset_path):

   person_path = os.path.join(dataset_path, person)

   if os.path.isdir(person_path):

       images = os.listdir(person_path)

       for image in images[:2]:

          image_path = os.path.join(person_path, image)

          img = cv2.imread(image_path)

          if img is not None:

              img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

              plt.imshow(img)
              plt.title(person)
              plt.axis("off")
              plt.show()

          else:
            print("Could not read:", image_path)