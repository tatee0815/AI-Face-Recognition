import cv2
import time
import os
from core.encoder import encode_known_faces
from core.recognizer import FaceRecognizer
from utils.camera import VideoCamera
from utils.display import draw_faces, draw_fps
from config import ENCODINGS_FILE

def main():
    if not os.path.exists(ENCODINGS_FILE):
        encode_known_faces()

    recognizer = FaceRecognizer()
    camera = VideoCamera(0)

    prev_time = 0
    frame_count = 0
    
    # Số lượng frame giữa mỗi lần gọi AI. 
    # Ví dụ: 30 nghĩa là AI quét 1 lần, 29 lần còn lại do thuật toán bám đuổi (tracker) đảm nhiệm.
    process_every_n_frames = 30  

    trackers = []
    face_names = []
    face_locations = []

    print("[INFO] Hệ thống Object Tracking. Nhấn 'q' để thoát.")
    while True:
        frame = camera.get_frame()
        if frame is None:
            break

        frame_count += 1

        # Giai đoạn 1: AI (Chậm) - Kích hoạt định kỳ
        if frame_count % process_every_n_frames == 0:
            face_locations, face_names = recognizer.recognize(frame)
            
            # Khởi tạo danh sách Tracker mới
            trackers = []
            for (top, right, bottom, left) in face_locations:
                # OpenCV Tracker yêu cầu format (x, y, w, h)
                w = right - left
                h = bottom - top
                bbox = (left, top, w, h)
                
                # Sử dụng MIL Tracker (có sẵn trong OpenCV 5)
                tracker = cv2.TrackerMIL_create()
                tracker.init(frame, bbox)
                trackers.append(tracker)
                
        # Giai đoạn 2: Tracking (Cực nhanh) - Chạy ở các frame còn lại
        else:
            face_locations = []
            new_trackers = []
            new_names = []
            
            for i, tracker in enumerate(trackers):
                success, bbox = tracker.update(frame)
                if success:
                    # Trả lại format (top, right, bottom, left) để vẽ
                    x, y, w, h = [int(v) for v in bbox]
                    face_locations.append((y, x + w, y + h, x))
                    new_trackers.append(tracker)
                    new_names.append(face_names[i])
            
            # Cập nhật lại danh sách (Tự loại bỏ nếu tracking bị mất)
            trackers = new_trackers
            face_names = new_names

        frame = draw_faces(frame, face_locations, face_names)

        curr_time = time.time()
        fps = 1 / (max(curr_time - prev_time, 0.001))
        prev_time = curr_time
        frame = draw_fps(frame, fps)

        cv2.imshow("Realtime Face Recognition (Tracking Mode)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
