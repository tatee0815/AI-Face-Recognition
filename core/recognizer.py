import os
import pickle
import numpy as np
import cv2
import face_recognition
from config import ENCODINGS_FILE, TOLERANCE, FRAME_RESIZE_SCALE

class FaceRecognizer:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.load_encodings()

    def load_encodings(self):
        if os.path.exists(ENCODINGS_FILE):
            with open(ENCODINGS_FILE, "rb") as f:
                data = pickle.load(f)
                self.known_face_encodings = data["encodings"]
                self.known_face_names = data["names"]
            print(f"[INFO] Đã nạp {len(self.known_face_names)} khuôn mặt từ bộ nhớ.")
        else:
            print("[WARNING] Chưa có file encodings.pkl. Hãy chạy encoder.py trước.")

    def recognize(self, frame):
        """
        Nhận diện khuôn mặt trong một frame.
        """
        # Thu nhỏ để xử lý nhanh hơn
        small_frame = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE_SCALE, fy=FRAME_RESIZE_SCALE)
        
        # Chuyển BGR (OpenCV) sang RGB (face_recognition)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Tìm các khuôn mặt trong ảnh hiện tại
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            # Xem khuôn mặt có khớp với dữ liệu đã biết không
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding, tolerance=TOLERANCE)
            name = "Unknown"

            if True in matches:
                # Tìm khoảng cách ngắn nhất (khuôn mặt giống nhất)
                face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = self.known_face_names[best_match_index]

            face_names.append(name)

        # Scale lại vị trí tọa độ khuôn mặt về kích thước gốc
        scale_back = int(1 / FRAME_RESIZE_SCALE)
        scaled_face_locations = []
        for (top, right, bottom, left) in face_locations:
            scaled_face_locations.append((top * scale_back, right * scale_back, bottom * scale_back, left * scale_back))

        return scaled_face_locations, face_names
