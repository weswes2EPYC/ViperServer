import socket
import struct
import cv2
import numpy as np
from threading import Thread
import queue

HOST = "0.0.0.0"
PORT = 9999
WIDTH, HEIGHT = 640, 480

def recv_all(sock, length):
    data = b""
    while len(data) < length:
        packet = sock.recv(length - len(data))
        if not packet:
            return None
        data += packet
    return data

def receive_thread(conn, frame_queue):
    """Continuously receive frames"""
    try:
        while True:
            length_bytes = recv_all(conn, 4)
            if not length_bytes:
                break
            frame_len = struct.unpack(">I", length_bytes)[0]
            frame_data = recv_all(conn, frame_len)
            if frame_data is None:
                break
            
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except:
                    pass
            frame_queue.put(frame_data)
    except Exception as e:
        print("Receive error:", e)

def send_thread(conn, processed_queue):
    """Continuously send processed frames"""
    try:
        while True:
            jpeg_bytes = processed_queue.get()
            if jpeg_bytes is None:
                break
            conn.sendall(struct.pack(">I", len(jpeg_bytes)))
            conn.sendall(jpeg_bytes)
    except Exception as e:
        print("Send error:", e)

def handle_client(conn, addr):
    print(f"[+] Connected by {addr}")
    
    frame_queue = queue.Queue(maxsize=2)
    processed_queue = queue.Queue(maxsize=2)
    
    recv_t = Thread(target=receive_thread, args=(conn, frame_queue))
    send_t = Thread(target=send_thread, args=(conn, processed_queue))
    recv_t.start()
    send_t.start()
    
    try:
        while True:
            frame_data = frame_queue.get()
            
            # Convert NV21 → BGR
            yuv = np.frombuffer(frame_data, dtype=np.uint8).reshape((HEIGHT * 3 // 2, WIDTH))
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV21)
            
            # Optional: display
            cv2.imshow("Server Stream", bgr)
            cv2.waitKey(1)
            
            # Encode with lower quality for speed
            ret, jpeg = cv2.imencode('.jpg', bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
            if ret:
                if processed_queue.full():
                    try:
                        processed_queue.get_nowait()
                    except:
                        pass
                processed_queue.put(jpeg.tobytes())
                
    except Exception as e:
        print("Processing error:", e)
    finally:
        processed_queue.put(None)
        recv_t.join()
        send_t.join()
        conn.close()
        cv2.destroyAllWindows()
        print(f"[-] Connection closed: {addr}")

def main():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen()
        print(f"[*] Listening on {HOST}:{PORT}")
        while True:
            conn, addr = s.accept()
            handle_client(conn, addr)

if __name__ == "__main__":
    main()