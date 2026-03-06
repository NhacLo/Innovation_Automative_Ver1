import socket

HOST = "127.0.0.1"  # localhost
PORT = 5000         # cổng lắng nghe

# Tạo socket TCP
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind((HOST, PORT))
server_socket.listen(1)

print(f"Server đang chạy tại {HOST}:{PORT}, chờ kết nối...")

conn, addr = server_socket.accept()
print(f"Kết nối từ {addr}")

while True:
    data = conn.recv(1024).decode("utf-8")
    if not data:
        break
    print("Nhận từ client:", data)

conn.close()
server_socket.close()
