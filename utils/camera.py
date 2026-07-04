import cv2

class VideoCamera:
    def __init__(self, src=0):
        self.video = cv2.VideoCapture(src)
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.video.isOpened():
            print("[ERROR] Không thể kết nối với Camera!")

    def get_frame(self):
        ret, frame = self.video.read()
        if not ret:
            return None
        return frame

    def release(self):
        self.video.release()
