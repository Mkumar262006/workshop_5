# SEC-DIP-19AI406-License-Plate-Detection-
```

Name: Manoj kumar S
Register Number: 212223240082
```


# Aim:
To implement a License Plate Detection system using OpenCV and Haar Cascade Classifier, draw bounding boxes, crop the detected region, and blur the license plate to improve privacy. The detection accuracy is improved by tuning Haar Cascade parameters.

# Software Used;
Python 3.7 or above OpenCV (opencv-python) NumPy Matplotlib Jupyter Notebook (Anaconda) Haar Cascade File: haarcascade_russian_plate_number.xml

# Algorithm:
Import necessary libraries such as OpenCV and Matplotlib Read the input vehicle image Convert the original image to grayscale for faster computation Load the Haar Cascade classifier for license plate detection Detect license plate using detectMultiScale function Draw rectangle around detected area Crop the detected region using numpy slicing with (x, y, w, h) values Apply median blurring on the cropped region Replace the original region with blurred version Display final result using Matplotlib

# Program:
```
# %% Import Libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt


# %% Read the Image
img = cv2.imread(r"C:\Users\acer\Downloads\WhatsApp Image 2026-12-04 at 16.21.58.jpeg")

if img is None:
    raise FileNotFoundError("Image not found. Check the image path.")


# %% Display Function
def display(img):
    plt.figure(figsize=(12, 8))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Image")
    plt.axis("off")
    plt.show()


# %% Display Original Image
display(img)


# %% Load Haar Cascade Classifier
plate_cascade = cv2.CascadeClassifier(
    r"C:\Users\acer\Downloads\file.xml"
)

if plate_cascade.empty():
    raise FileNotFoundError("Haar Cascade XML file not found.")


# %% Detect License Plate
def detect_plate(img):
    img_copy = img.copy()

    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)

    plate_rects = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in plate_rects:
        cv2.rectangle(
            img_copy,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            3
        )

    return img_copy


# %% Display Detected License Plate
detected = detect_plate(img)
display(detected)


# %% Detect and Blur License Plate
def detect_and_blur_plate(img):
    img_copy = img.copy()

    gray = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)

    plate_rects = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in plate_rects:

        # Extract License Plate Region
        roi = img_copy[y:y+h, x:x+w]

        # Apply Median Blur
        blurred_roi = cv2.medianBlur(roi, 15)

        # Replace Original Region with Blurred Region
        img_copy[y:y+h, x:x+w] = blurred_roi

    return img_copy


# %% Display Final Blurred Image
result = detect_and_blur_plate(img)

display(result)


# %% Compare Original and Blurred Images
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("License Plate Blurred")
plt.axis("off")

plt.tight_layout()
plt.show()
```
# Output:
<img width="617" height="369" alt="image" src="https://github.com/user-attachments/assets/bbe1e785-9bb6-4bd1-9d75-19a27820a394" />

<img width="623" height="356" alt="image" src="https://github.com/user-attachments/assets/4fd89ffc-87c7-40f6-93f5-ab7e4da50bcb" />

<img width="622" height="362" alt="image" src="https://github.com/user-attachments/assets/bcf48ea0-314b-40f6-905f-4f2924083be4" />



# Modification Done:
Parameter tuning was performed by adjusting scaleFactor and minNeighbors values in detectMultiScale to improve accuracy and reduce false detections. Median blur was applied to protect license plate information.

# Result:
The License Plate Detection system was successfully implemented using OpenCV and Haar Cascade. The detected license plate region was blurred using median filtering. The modified values improved overall detection performance and output quality.

# Conclusion:
This workshop demonstrates how classical computer vision methods like Haar Cascades can be used for real-time applications such as automated toll systems, smart parking, and traffic surveillance. Proper preprocessing and parameter tuning significantly improve detection results.
