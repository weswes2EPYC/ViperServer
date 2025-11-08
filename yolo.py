import socket
import struct
import cv2
import numpy as np
from threading import Thread
import queue
import time
from ultralytics import YOLO

HOST = "0.0.0.0"
PORT = 9999
WIDTH, HEIGHT = 640, 480

# Load YOLOv11 models
print("[*] Loading YOLOv11 segmentation model...")
seg_model = YOLO('yolo11n-seg.pt')  # Segmentation model
print("[*] Loading YOLOv11 pose model...")
pose_model = YOLO('yolo11n-pose.pt')  # Pose estimation model
print("[*] Models loaded successfully")

def recv_all(sock, length):
    data = b""
    while len(data) < length:
        packet = sock.recv(length - len(data))
        if not packet:
            return None
        data += packet
    return data

# Update receive_thread to read ML flag
def receive_thread(conn, frame_queue):
    try:
        while True:
            header = recv_all(conn, 5)
            if not header:
                break

            frame_len = struct.unpack(">I", header[:4])[0]
            ml_flag = bool(header[4])

            frame_data = recv_all(conn, frame_len)
            if frame_data is None:
                break

            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except:
                    pass
            frame_queue.put({'data': frame_data, 'ml_flag': ml_flag})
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

def draw_person_segmentation(frame, seg_results):
    """Draw segmentation masks only for people (class 0)"""
    if seg_results[0].masks is None:
        return frame
    
    annotated = frame.copy()
    masks = seg_results[0].masks.data.cpu().numpy()
    boxes = seg_results[0].boxes
    
    for i, (mask, box) in enumerate(zip(masks, boxes)):
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        
        # Only process person class (class 0 in COCO)
        if cls == 0:
            # Resize mask to frame size
            mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
            mask_bool = mask_resized > 0.5
            
            # Create colored overlay for person
            color = (0, 255, 0)  # Green for people
            overlay = annotated.copy()
            overlay[mask_bool] = color
            
            # Blend overlay with original frame
            annotated = cv2.addWeighted(annotated, 0.7, overlay, 0.3, 0)
            
            # Draw bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Add label
            label = f'Person {conf:.2f}'
            cv2.putText(annotated, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return annotated

def draw_pose_keypoints(frame, pose_results):
    """Draw pose keypoints and skeleton for people"""
    if pose_results[0].keypoints is None:
        return frame
    
    annotated = frame.copy()
    keypoints = pose_results[0].keypoints.data.cpu().numpy()
    
    # COCO keypoint connections (skeleton)
    skeleton = [
        (0, 1), (0, 2), (1, 3), (2, 4),  # Head
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
        (5, 11), (6, 12), (11, 12),  # Torso
        (11, 13), (13, 15), (12, 14), (14, 16)  # Legs
    ]
    
    # Colors for different body parts
    colors = {
        'head': (255, 0, 0),      # Blue
        'arms': (0, 255, 255),    # Yellow
        'torso': (255, 0, 255),   # Magenta
        'legs': (0, 165, 255)     # Orange
    }
    
    for person_kpts in keypoints:
        # Draw skeleton connections
        for i, (start, end) in enumerate(skeleton):
            if person_kpts[start][2] > 0.5 and person_kpts[end][2] > 0.5:  # confidence threshold
                x1, y1 = int(person_kpts[start][0]), int(person_kpts[start][1])
                x2, y2 = int(person_kpts[end][0]), int(person_kpts[end][1])
                
                # Choose color based on body part
                if i < 4:
                    color = colors['head']
                elif i < 9:
                    color = colors['arms']
                elif i < 12:
                    color = colors['torso']
                else:
                    color = colors['legs']
                
                cv2.line(annotated, (x1, y1), (x2, y2), color, 2)
        
        # Draw keypoints
        for kpt in person_kpts:
            if kpt[2] > 0.5:  # confidence threshold
                x, y = int(kpt[0]), int(kpt[1])
                cv2.circle(annotated, (x, y), 4, (0, 255, 0), -1)
                cv2.circle(annotated, (x, y), 4, (255, 255, 255), 1)
    
    return annotated

def handle_client(conn, addr):
    print(f"[+] Connected by {addr}")
    
    frame_queue = queue.Queue(maxsize=2)
    processed_queue = queue.Queue(maxsize=2)
    
    recv_t = Thread(target=receive_thread, args=(conn, frame_queue))
    send_t = Thread(target=send_thread, args=(conn, processed_queue))
    recv_t.daemon = True
    send_t.daemon = True
    recv_t.start()
    send_t.start()
    
    target_fps = 60
    frame_time = 1.0 / target_fps

    try:
        while True:
            start_time = time.time()
            frame_data = frame_queue.get()

            # Convert NV21 → BGR
            yuv = np.frombuffer(frame_data['data'], dtype=np.uint8).reshape((HEIGHT * 3 // 2, WIDTH))
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV21)

            # Check ML flag
            if frame_data['ml_flag']:
                # Run ML
                seg_results = seg_model(bgr, verbose=False, conf=0.25, classes=[0])
                pose_results = pose_model(bgr, verbose=False, conf=0.25)
                annotated_frame = draw_person_segmentation(bgr, seg_results)
                annotated_frame = draw_pose_keypoints(annotated_frame, pose_results)
            else:
                annotated_frame = bgr  # raw frame

            # Optional display
            cv2.imshow("Stream", annotated_frame)
            cv2.waitKey(1)

            # Encode and send
            ret, jpeg = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
            if ret:
                if processed_queue.full():
                    try:
                        processed_queue.get_nowait()
                    except:
                        pass
                processed_queue.put(jpeg.tobytes())

            # FPS control
            elapsed = time.time() - start_time
            sleep_time = frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                print(f"Warning: Processing took {elapsed:.3f}s (target: {frame_time:.3f}s)")

    except Exception as e:
        print("Processing error:", e)
    finally:
        processed_queue.put(None)
        recv_t.join(timeout=1)
        send_t.join(timeout=1)
        conn.close()
        cv2.destroyAllWindows()
        print(f"[-] Connection closed: {addr}")

def main():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((HOST, PORT))
        s.listen()
        print(f"[*] Listening on {HOST}:{PORT}")
        print(f"[*] Waiting for connections...")
        while True:
            conn, addr = s.accept()
            handle_client(conn, addr)

if __name__ == "__main__":
    main()