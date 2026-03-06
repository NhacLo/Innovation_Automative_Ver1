#!/usr/bin/env python3
import cv2
import socket
import time
import numpy as n
from collections import deque, Counter
from deepface import DeepFace

# ==========================
# ⚙️ CONFIG
# ==========================
#HOST = "10.207.136.249"      # Server IP
#PORT = 8888             # Server port
#HOST = "127.0.0.1"  # localhost
#PORT = 5000         # cổng lắng nghe

HOST = "10.160.105.249"
PORT = 8888 
ANALYZE_INTERVAL = 5    # Analyze every N frames
FRAME_DELAY = 0.05      # ~20 FPS
BRIGHTNESS_ALPHA = 1.3  # Brightness gain
BRIGHTNESS_BETA = 15    # Brightness offset
GAUSSIAN_BLUR = (3, 3)  # Slight smoothing
ACTIVE_DURATION = 30    # Seconds before auto-reset
FILTER_WINDOW = 20      # Number of frames for smoothing

door_switch = 0
door_start_time = None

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
# 📦 PRELOAD DEEPFACE MODEL
# ==========================
print("⏳ Loading DeepFace gender model...")

print("✅ Gender model loaded.")

# ==========================
# 📸 CAMERA
# ==========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Could not open camera.")
    exit()

frame_count = 0
gender_buffer = deque(maxlen=FILTER_WINDOW)

print("💡 Press '1' to start, '0' to stop, 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame capture failed.")
        break

    frame_count += 1

    # Enhance frame for low light
    frame = cv2.convertScaleAbs(frame, alpha=BRIGHTNESS_ALPHA, beta=BRIGHTNESS_BETA)
    frame = cv2.GaussianBlur(frame, GAUSSIAN_BLUR, 0)

    gender_label = "Paused"
    total_people = 0

    # Auto reset door_switch after ACTIVE_DURATION
    if door_switch == 1 and door_start_time is not None:
        if time.time() - door_start_time > ACTIVE_DURATION:
            print("⏱️ 30 seconds elapsed — resetting door_switch to 0.")
            door_switch = 0
            door_start_time = None
            gender_buffer.clear()

    if door_switch == 1 and frame_count % ANALYZE_INTERVAL == 0:
        try:
            # Analyze frame with DeepFace
            results = DeepFace.analyze(
                img_path=frame,
                actions=['gender'],
                detector_backend='retinaface',
                enforce_detection=False
            )

            # Normalize results
            if isinstance(results, dict):
                results = [results]

            total_people = len(results)
            gender_buffer.clear()

            # Choose rightmost face
            if results:
                rightmost = max(results, key=lambda r: r["region"]["x"] + r["region"]["w"])
                region = rightmost["region"]
                x, y, w, h = region["x"], region["y"], region["w"], region["h"]
                gender = rightmost["dominant_gender"]
                gender_buffer.append(gender)

                # Smoothed gender
                most_common = Counter(gender_buffer).most_common(1)
                gender_label = most_common[0][0] if most_common else gender

                color = (255, 0, 0) if gender_label == "Man" else (255, 0, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, gender_label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Send info via socket
            # Encode gender + total into 1 byte
            gender_code = 0
            if gender_label.lower().startswith("man"):
                gender_code = 1
            elif gender_label.lower().startswith("woman"):
                gender_code = 2

            total_encoded = min(total_people, 15)
            byte_value = (total_encoded << 4) | (gender_code & 0x0F)
            byte_value = str(format(byte_value, '08b'))  # Convert to 8-bit binary string
            byte_value = int(byte_value, 2)

            try:
                # client_socket.sendall(bytearray([byte_value]))
                client_socket.send(bytearray([byte_value]))
                # client_socket.sendall(byte_value)
                print(f"📤 Sent byte: {byte_value:08b} (total={total_encoded}, gender={gender_code})")
            except:
                print("⚠️ Lost connection to server.")
                break


        except Exception as e:
            print(f"⚠️ Error analyzing frame: {e}")

    #else:
    #    message = "SystemPaused\n"
    #    try:
    #        client_socket.sendall(message.encode("utf-8"))
    #    except:
    #        pass

    # Display info
    info_text = f"Door: {'OPEN' if door_switch else 'CLOSED'} | Gender: {gender_label} | Total: {total_people}"
    cv2.putText(frame, info_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("DeepFace Gender Counter", frame)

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
