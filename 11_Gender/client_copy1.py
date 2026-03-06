#!/usr/bin/env python3
import cv2
import socket
import time
import numpy as np
from collections import deque, Counter

# ==========================
# ⚙️ CONFIG
# ==========================
HOST = "10.160.105.249"
PORT = 5000            # Port
CONF_THRESHOLD = 0.6   # Confidence threshold for face detection
FRAME_DELAY = 0.1      # Frame delay (≈10 FPS)
BRIGHTNESS_ALPHA = 1.3 # Brightness gain
BRIGHTNESS_BETA = 15   # Brightness offset
GAUSSIAN_BLUR = (3, 3) # Slight smoothing
GENDER_LIST = ["Male", "Female"]
ACTIVE_DURATION = 30   # Seconds to auto reset
FILTER_WINDOW = 50   # Number of detections for smoothing filter

door_switch = 0
door_start_time = None

# ==========================
# 📦 MODEL PATHS
# ==========================
FACE_PROTO = "deploy.prototxt"
FACE_MODEL = "res10_300x300_ssd_iter_140000_fp16.caffemodel"
GENDER_PROTO = "gender_deploy.prototxt"
GENDER_MODEL = "gender_net.caffemodel"

# ==========================
# 🧠 LOAD MODELS
# ==========================
print("⏳ Loading models...")
face_net = cv2.dnn.readNetFromCaffe(FACE_PROTO, FACE_MODEL)
gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO, GENDER_MODEL)
print("✅ Models loaded successfully.")

# ==========================
# 🔌 SOCKET CLIENT
# ==========================
client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
while True:
    try:
        client_socket.connect((HOST, PORT))
        print(f"✅ Connected to server at {HOST}:{PORT}")
        break
    except:
        print("⏳ Waiting for server connection...")
        time.sleep(2)

# ==========================
# 📸 CAMERA
# ==========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not open camera.")
    exit()

# ==========================
# 🔁 BUFFER FOR SMOOTHING FILTER
# ==========================
gender_buffer = deque(maxlen=FILTER_WINDOW)

# ==========================
# 🔁 MAIN LOOP
# ==========================
print("💡 Type '1' to start, '0' to stop, or 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame capture failed.")
        break

    # Enhance frame for low light
    frame = cv2.convertScaleAbs(frame, alpha=BRIGHTNESS_ALPHA, beta=BRIGHTNESS_BETA)
    frame = cv2.GaussianBlur(frame, GAUSSIAN_BLUR, 0)

    gender_label = "Paused"
    total_people = 0

    # Auto reset door_switch after time limit
    if door_switch == 1 and door_start_time is not None:
        elapsed = time.time() - door_start_time
        if elapsed > ACTIVE_DURATION:
            print("⏱️ 30 seconds elapsed — resetting door_switch to 0.")
            door_switch = 0
            door_start_time = None
            gender_buffer.clear()

    if door_switch == 1:
        # Face detection
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300),
                                     (104.0, 177.0, 123.0), False, False)
        face_net.setInput(blob)
        detections = face_net.forward()

        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > CONF_THRESHOLD:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype(int)
                faces.append((x1, y1, x2, y2))

        total_people = len(faces)

        # Gender recognition for rightmost face
        if faces:
            rightmost_face = max(faces, key=lambda b: b[2])
            (x1, y1, x2, y2) = rightmost_face
            face_img = frame[y1:y2, x1:x2]

            if face_img.size > 0:
                blob = cv2.dnn.blobFromImage(
                    face_img, 1.0, (227, 227),
                    (78.4263377603, 87.7689143744, 114.895847746),
                    swapRB=False
                )
                gender_net.setInput(blob)
                gender_preds = gender_net.forward()
                gender = GENDER_LIST[gender_preds[0].argmax()]

                gender_buffer.append(gender)  # Add to filter buffer

                # Smoothed gender prediction
                most_common = Counter(gender_buffer).most_common(1)
                gender_label = most_common[0][0] if most_common else gender

                color = (255, 0, 0) if gender_label == "Male" else (255, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, gender_label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Only send after enough samples collected
        if len(gender_buffer) >= FILTER_WINDOW:
            message = f"Gender={gender_label},Total={total_people}\n"
            try:
                client_socket.sendall(message.encode("utf-8"))
                print(f"📤 Sent (smoothed): {message.strip()}")
            except:
                print("⚠️ Lost connection to server.")
                break

    else:
        message = "SystemPaused\n"
        try:
            client_socket.sendall(message.encode("utf-8"))
        except:
            pass
        print("⏸️ Door closed — processing paused.")

    # Display info
    info_text = f"Door: {'OPEN' if door_switch else 'CLOSED'} | Gender: {gender_label} | Total: {total_people}"
    cv2.putText(frame, info_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Gender & People Counter (Smoothed)", frame)

    # Keyboard control
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("👋 Exiting...")
        break
    elif key == ord('1'):
        if door_switch == 0:
            door_switch = 1
            door_start_time = time.time()
            gender_buffer.clear()
            print("🚪 Door opened — system active.")
    elif key == ord('0'):
        door_switch = 0
        door_start_time = None
        gender_buffer.clear()
        print("🚪 Door closed — system paused.")

    time.sleep(FRAME_DELAY)

# ==========================
# 🧹 CLEANUP
# ==========================
cap.release()
client_socket.close()
cv2.destroyAllWindows()
