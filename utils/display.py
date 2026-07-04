import cv2

def draw_faces(frame, face_locations, face_names):
    """
    Vẽ khung chữ nhật xung quanh khuôn mặt và hiển thị tên.
    """
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Đổi màu dựa trên việc có nhận diện được không
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        
        # Vẽ khung quanh khuôn mặt
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

        # Vẽ nền chữ
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        
        # Viết tên
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.8, (255, 255, 255), 1)

    return frame

def draw_fps(frame, fps):
    """
    Hiển thị FPS (Frames Per Second) trên góc trái màn hình.
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), font, 0.7, (255, 255, 0), 2)
    return frame
