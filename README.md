# AI Face Recognition Realtime (Tối ưu hóa Tracking)

Dự án này là một hệ thống Nhận diện khuôn mặt thời gian thực (Realtime Face Recognition) được xây dựng trên ngôn ngữ Python. Điểm đặc biệt của dự án là nó được tối ưu hóa cực kỳ sâu để có thể chạy mượt mà trên các CPU thông thường (không cần GPU) bằng sự kết hợp giữa thuật toán Deep Learning và thuật toán Object Tracking.

---

## 🧠 Nguyên lý hoạt động

Nếu chỉ dùng trí tuệ nhân tạo (AI) để quét và nhận diện khuôn mặt ở **từng khung hình (frame) một**, CPU sẽ bị vắt kiệt sức và dẫn đến hiện tượng giật lag, rớt khung hình (chỉ còn khoảng 2-5 FPS). Để giải quyết vấn đề này, hệ thống hoạt động dựa trên 2 giai đoạn xen kẽ nhau:

### Giai đoạn 1: AI Detection (Nhận diện - Chậm nhưng Chính xác)
- **Chu kỳ:** Xảy ra 1 lần duy nhất sau mỗi 30 khung hình (khoảng 1 giây).
- **Cách hoạt động:** Camera chụp lại 1 frame, gửi cho bộ lõi `dlib` và `face_recognition`. Thuật toán HOG (Histogram of Oriented Gradients) sẽ quét để khoanh vùng khuôn mặt. Sau đó, một mạng Neural Network sẽ trích xuất khuôn mặt đó thành một mảng vector gồm 128 con số (128-d face encoding). Mảng này được đem so sánh với dữ liệu khuôn mặt đã biết (`encodings.pkl`) để tìm ra ai đang ở trong hình.
- **Kết quả:** Trả về Tọa độ khuôn mặt và Tên người.

### Giai đoạn 2: Object Tracking (Bám đuổi - Cực kỳ Nhanh)
- **Chu kỳ:** Xảy ra liên tục ở 29 khung hình tiếp theo.
- **Cách hoạt động:** AI hoàn toàn "đi ngủ" để nhường lại 100% tài nguyên CPU cho **MIL Tracker** (một thuật toán theo dõi vật thể có sẵn trong OpenCV). Tracker này không hiểu khuôn mặt là gì, nó chỉ lấy cái khung tọa độ mà AI vừa chỉ định ở Giai đoạn 1, ghi nhớ màu sắc/góc cạnh, và di chuyển cái khung đó chạy theo vật thể ở các frame tiếp theo.
- **Kết quả:** Camera chạy mượt mà không độ trễ, đạt hiệu suất lên tới 30-60 FPS. Khung viền bám dính lấy khuôn mặt theo thời gian thực.

---

## 📁 Cấu trúc thư mục

```text
AI/
│
├── data/                       # Quản lý dữ liệu tĩnh
│   ├── known_faces/            # Nơi bỏ các ảnh khuôn mặt gốc (Ví dụ: main.jpg)
│   └── encodings.pkl           # File vector đặc trưng được tạo tự động bởi thuật toán
│
├── core/                       # Lõi xử lý trí tuệ nhân tạo (Não bộ)
│   ├── encoder.py              # Quét thư mục known_faces, trích xuất 128-d vector và lưu file .pkl
│   └── recognizer.py           # Nhận frame ảnh, tìm khuôn mặt và so sánh với vector đã biết
│
├── utils/                      # Công cụ hỗ trợ xử lý luồng tĩnh (Tay chân)
│   ├── camera.py               # Mở webcam, ép độ phân giải (640x480) để tăng tốc độ I/O
│   └── display.py              # Xử lý đồ họa: Vẽ box, in tên, render FPS lên màn hình
│
├── config.py                   # Cấu hình hằng số (Đường dẫn, Tolerance sai số, Scale size...)
├── main.py                     # Điểm khởi chạy chính (Entry point), kết nối vòng lặp Tracking & AI
└── requirements.txt            # Danh sách thư viện
```

---

## 🚀 Hướng dẫn Cài đặt & Sử dụng

### 1. Chuẩn bị môi trường (Khuyên dùng Môi trường ảo)
Tạo và kích hoạt môi trường ảo (Virtual Environment) để tránh xung đột thư viện:
```bash
python -m venv venv
.\venv\Scripts\activate  # (Dành cho Windows Powershell)
```

### 2. Cài đặt Thư viện
Bạn cài đặt các thư viện lõi thông qua file requirements:
```bash
pip install -r requirements.txt
```
*(**Lưu ý quan trọng:** Cấu hình chuẩn của dự án yêu cầu `numpy<2` (phiên bản 1.26.x) để tránh lỗi đụng độ bộ nhớ C++ với các file build sẵn của `dlib` trên Windows).*

> [!WARNING]
> **Khắc phục lỗi cài đặt `dlib` trên Windows (Python 3.12)**
> Nếu chạy lệnh trên báo lỗi đỏ không thể build `dlib` (do máy thiếu Visual Studio C++ Build Tools và CMake), bạn có thể cài đặt bằng file biên dịch sẵn mà không cần cài đặt Visual Studio nặng nề:
> 1. Tải file `.whl` của `dlib` dành cho Python 3.12: [dlib-19.24.99-cp312-cp312-win_amd64.whl](https://github.com/z-mahmud22/Dlib_Windows_Python3.x/raw/main/dlib-19.24.99-cp312-cp312-win_amd64.whl)
> 2. Mở terminal, điều hướng đến thư mục chứa file vừa tải (hoặc copy file vào thư mục dự án).
> 3. Cài đặt `dlib` thủ công bằng lệnh (nhớ kích hoạt môi trường ảo trước):
>    ```bash
>    pip install dlib-19.24.99-cp312-cp312-win_amd64.whl
>    ```
> 4. Sau khi cài xong `dlib`, chạy lại lệnh `pip install -r requirements.txt` để hoàn tất cài đặt các thư viện còn lại.


### 3. Nạp dữ liệu khuôn mặt
- Chuẩn bị một bức ảnh rõ mặt của bạn.
- Đổi tên bức ảnh thành tên bạn muốn hiển thị (ví dụ: `main.jpg`, `admin.png`).
- Bỏ bức ảnh đó vào thư mục `data/known_faces/`.

### 4. Khởi chạy
Tại terminal đang kích hoạt `(venv)`, gõ lệnh:
```bash
python main.py
```
Trong lần chạy đầu tiên, hệ thống sẽ tự động quét ảnh của bạn và sinh ra file `encodings.pkl`. Sau đó Camera sẽ bật lên và hệ thống bắt đầu quá trình nhận diện kết hợp Tracking.

*Nhấn phím **'q'** trên bàn phím khi muốn tắt hệ thống.*
