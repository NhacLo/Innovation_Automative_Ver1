import cv2
from deepface import DeepFace
import socket
import os
import csv
import numpy as np
from datetime import datetime

# ==========================
# ⚙️ CONFIG
# ==========================
FACE_SELECT_MODE = "identify"   # default mode
ANALYZE_INTERVAL = 10           # giảm tải CPU
DRIVER_DB_PATH = "drivers"      # thư mục chứa ảnh tài xế đã đăng ký
LOG_FILE = "driver_log.csv"     # file lưu log
SIMILARITY_THRESHOLD = 0.6      # ngưỡng nhận diện (ArcFace: 0.5–0.7)
FALLBACK_DELAY = 5              # sau bao nhiêu lần unknown thì mới fallback

#HOST = "10.207.136.249"
#PORT = 8888

HOST = "127.0.0.1"  # localhost
PORT = 5000         # cổng lắng nghe


# ==========================
# 🔌 Socket client
# ==========================
client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client_socket.connect((HOST, PORT))

# ==========================
# 📸 Webcam
# ==========================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not open webcam.")
    exit()

print(f"✅ Mode: {FACE_SELECT_MODE}")
print(f"✅ Analyze every {ANALYZE_INTERVAL} frames")

frame_count = 0
last_output = "Unknown"
auto_switch_enabled = True
current_mode = FACE_SELECT_MODE
unknown_counter = 0  # đếm số lần không nhận diện được

# ==========================
# 🧠 Load ảnh tài xế (đa ảnh / thư mục con)
# ==========================
driver_db = []
if not os.path.exists(DRIVER_DB_PATH):
    os.makedirs(DRIVER_DB_PATH)
    print("⚠️ Đã tạo thư mục 'drivers/'. Thêm ảnh hoặc thư mục tài xế để nhận diện.")

print("📥 Đang nạp dữ liệu tài xế...")

for driver_folder in os.listdir(DRIVER_DB_PATH):
    driver_path = os.path.join(DRIVER_DB_PATH, driver_folder)
    if os.path.isdir(driver_path):
        print(f"📂 Nạp ảnh của {driver_folder}...")
        for img_file in os.listdir(driver_path):
            if img_file.lower().endswith((".jpg", ".png", ".jpeg")):
                img_path = os.path.join(driver_path, img_file)
                try:
                    rep = DeepFace.represent(
                        img_path=img_path,
                        model_name="ArcFace",
                        detector_backend="retinaface",
                        enforce_detection=True
                    )[0]["embedding"]
                    rep = np.array(rep)
                    rep = rep / np.linalg.norm(rep)  # ✅ chuẩn hóa vector
                    driver_db.append({
                        "name": driver_folder,
                        "embedding": rep
                    })
                except Exception as e:
                    print(f"⚠️ Lỗi nạp {img_file}: {e}")

print(f"✅ Tổng ảnh embeddings loaded: {len(driver_db)}")

# ==========================
# 🧾 Ghi log CSV
# ==========================
def log_to_csv(mode, output, confidence):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    write_header = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "mode", "output", "confidence"])
        writer.writerow([timestamp, mode, output, f"{confidence:.2f}"])

# ==========================
# 🔁 Main loop
# ==========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    try:
        if frame_count % ANALYZE_INTERVAL == 0:
            output_text = "Unknown"
            confidence = 0.0

            # ==========================
            # 👁 MODE: Identify driver
            # ==========================
            if current_mode == "identify" and len(driver_db) > 0:
                try:
                    face_reps = DeepFace.represent(
                        img_path=frame,
                        model_name="ArcFace",
                        detector_backend="retinaface",
                        enforce_detection=False
                    )

                    if not face_reps:
                        output_text = "no_face"
                    else:
                        embedding = np.array(face_reps[0]["embedding"])
                        embedding = embedding / np.linalg.norm(embedding)  # ✅ chuẩn hóa
                        best_match = "unknown"
                        min_dist = float("inf")

                        for driver in driver_db:
                            dist = np.linalg.norm(driver["embedding"] - embedding)
                            print(f"🧠 {driver['name']} distance={dist:.3f}")  # ✅ debug log
                            if dist < min_dist:
                                min_dist = dist
                                best_match = driver["name"]

                        confidence = round(max(0.0, 1.0 - (min_dist / SIMILARITY_THRESHOLD)), 2)

                        if min_dist < SIMILARITY_THRESHOLD:
                            output_text = best_match
                            unknown_counter = 0
                        else:
                            output_text = "unknown"
                            unknown_counter += 1

                            if auto_switch_enabled and unknown_counter >= FALLBACK_DELAY:
                                current_mode = "gender"
                                unknown_counter = 0
                                print("🔄 Không nhận ra tài xế → chuyển sang nhận dạng giới tính")

                except Exception as e:
                    print("⚠️ Lỗi nhận diện tài xế:", e)
                    unknown_counter += 1
                    if auto_switch_enabled and unknown_counter >= FALLBACK_DELAY:
                        current_mode = "gender"
                        unknown_counter = 0

            # ==========================
            # 👤 MODE: Gender recognition
            # ==========================
            elif current_mode == "gender":
                try:
                    results = DeepFace.analyze(
                        frame,
                        actions=['gender'],
                        detector_backend='retinaface',
                        enforce_detection=False
                    )

                    if isinstance(results, dict):
                        results = [results]

                    if len(results) > 0:
                        face = results[0]
                        gender = face["dominant_gender"]
                        region = face.get("region", {})
                        x, y, w, h = region.get("x", 0), region.get("y", 0), region.get("w", 0), region.get("h", 0)
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,0,255), 2)
                        cv2.putText(frame, gender, (x, y-10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
                        output_text = gender
                        confidence = 1.0
                    else:
                        output_text = "unknown"

                    # Sau vài chu kỳ → thử lại nhận diện tài xế
                    if frame_count % (ANALYZE_INTERVAL * 8) == 0 and len(driver_db) > 0:
                        current_mode = "identify"
                        print("🔁 Thử lại nhận diện tài xế...")

                except Exception as e:
                    print("⚠️ Lỗi nhận dạng giới tính:", e)
                    output_text = "unknown"

            # ==========================
            # 🔽 Send + Log
            # ==========================
            message = f"{output_text}:{confidence:.2f}\n"
            client_socket.sendall(message.encode("utf-8"))
            last_output = message
            log_to_csv(current_mode, output_text, confidence)

        else:
            message = last_output

        # ==========================
        # 💬 Hiển thị lên frame
        # ==========================
        status = f"Mode: {current_mode.upper()} | Output: {message} | AutoSwitch: {'ON' if auto_switch_enabled else 'OFF'}"
        cv2.putText(frame, status, (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    except Exception as e:
        print("⚠️ Lỗi tổng:", e)

    cv2.imshow("Driver Monitor - DeepFace", frame)

    # ==========================
    # ⌨️ Keyboard control
    # ==========================
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('g'):
        auto_switch_enabled = not auto_switch_enabled
        print(f"🌀 Auto-switch mode {'BẬT' if auto_switch_enabled else 'TẮT'}")

cap.release()
client_socket.close()
cv2.destroyAllWindows()
