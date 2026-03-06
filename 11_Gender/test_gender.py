# import cv2
# import numpy as np

# # Load pre-trained model (you can use any available gender detection model)
# MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
# prototxt_path = "deploy_gender.prototxt"
# caffemodel_path = "gender_net.caffemodel"

# gender_net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)

# gender_list = ["Male", "Female"]

# # Open webcam
# cap = cv2.VideoCapture(0)

# if not cap.isOpened():
#     print("Error: Could not open webcam.")
#     exit()

# while True:
#     ret, frame = cap.read()
#     if not ret:
#         print("Error: Failed to capture image.")
#         break

#     # Preprocess the frame
#     blob = cv2.dnn.blobFromImage(
#         frame, scalefactor=1.0, size=(227, 227), mean=MODEL_MEAN_VALUES, swapRB=False, crop=False
#     )

#     # Perform gender detection
#     gender_net.setInput(blob)
#     gender_preds = gender_net.forward()
#     gender = gender_list[gender_preds[0].argmax()]

#     # Display the result
#     label = f"Gender: {gender}"
#     cv2.putText(frame, label, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
#     print(label)
#     # cv2.imshow("Gender Detection", frame)

#     # Break the loop if 'q' is pressed
#     # if cv2.waitKey(1) & 0xFF == ord('q'):
#     #     break

# # Release resources
# cap.release()
# cv2.destroyAllWindows()

import cv2
import numpy as np

# Load pre-trained model for gender detection
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
prototxt_path = "C:/Hackathon_environment/VMP/Move_Hackathon2024/11_Gender/deploy_gender.prototxt"
caffemodel_path = "C:/Hackathon_environment/VMP/Move_Hackathon2024/11_Gender/gender_net.caffemodel"
gender_net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)
gender_list = ["Male", "Female"]

# Load pre-trained model for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture image.")
        break

    # Convert frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    face_count = len(faces)

    for (x, y, w, h) in faces:
        # Extract face region of interest (ROI)
        face_roi = frame[y:y+h, x:x+w]
        
        # Preprocess the face for gender detection
        blob = cv2.dnn.blobFromImage(
            face_roi, scalefactor=1.0, size=(227, 227), mean=MODEL_MEAN_VALUES, swapRB=False, crop=False
        )

        # Perform gender detection
        gender_net.setInput(blob)
        gender_preds = gender_net.forward()
        gender = gender_list[gender_preds[0].argmax()]
        
        # Draw rectangle around the face and label with gender
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
        label = f"{gender}"
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        print(label)

    # Display the number of faces detected
    count_label = f"Faces detected: {face_count}"
    cv2.putText(frame, count_label, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)

    # # Show the frame
    cv2.imshow("Face and Gender Detection", frame) 

    # # Break the loop if 'q' is pressed
    # cv2.waitKey(1)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    print(count_label)

# Release resources
cap.release()
cv2.destroyAllWindows()
