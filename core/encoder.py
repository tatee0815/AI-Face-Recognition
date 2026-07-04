import os
import pickle
import face_recognition
from config import KNOWN_FACES_DIR, ENCODINGS_FILE

def encode_known_faces():
    """
    Quét thư mục known_faces, lấy vector đặc trưng và lưu vào encodings.pkl.
    """
    known_encodings = []
    known_names = []

    print("[INFO] Đang nạp dữ liệu khuôn mặt đã biết...")
    
    if not os.path.exists(KNOWN_FACES_DIR):
        print(f"[WARNING] Không tìm thấy thư mục {KNOWN_FACES_DIR}")
        return False
        
    for file_name in os.listdir(KNOWN_FACES_DIR):
        if file_name.endswith(('.jpg', '.jpeg', '.png')):
            # Lấy tên từ file (ví dụ: main.jpg -> main)
            name = os.path.splitext(file_name)[0]
            image_path = os.path.join(KNOWN_FACES_DIR, file_name)
            # Tải ảnh và lấy encoding (Dùng cv2 để đảm bảo chuẩn RGB 8-bit)
            import cv2
            img = cv2.imread(image_path)
            if img is None:
                print(f"[ERROR] Không thể đọc được ảnh {file_name}. Có thể file bị lỗi.")
                continue
            image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(image)
            
            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                known_names.append(name)
                print(f"[INFO] Đã thêm đặc trưng của: {name}")
            else:
                print(f"[WARNING] Không tìm thấy khuôn mặt trong ảnh {file_name}")

    # Lưu dữ liệu
    print("[INFO] Đang lưu trữ dữ liệu...")
    data = {"encodings": known_encodings, "names": known_names}
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(data, f)
        
    print(f"[INFO] Đã lưu xong {len(known_names)} khuôn mặt vào {ENCODINGS_FILE}")
    return True

if __name__ == "__main__":
    encode_known_faces()
