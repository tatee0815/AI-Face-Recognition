import os

# Đường dẫn thư mục
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
KNOWN_FACES_DIR = os.path.join(DATA_DIR, 'known_faces')
ENCODINGS_FILE = os.path.join(DATA_DIR, 'encodings.pkl')

# Cấu hình AI
TOLERANCE = 0.5  # Ngưỡng chấp nhận khuôn mặt, càng thấp càng khắt khe
FRAME_RESIZE_SCALE = 0.25  # Tỉ lệ thu nhỏ khung hình để tăng tốc xử lý (1/4)
