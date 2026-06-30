# 📊 Dataset Specifications: `sensor_data_final_processed.csv`

Tài liệu này mô tả chi tiết các đặc trưng kỹ thuật (features) có trong bộ dữ liệu đã qua tiền xử lý, được tối ưu hóa cho việc huấn luyện mô hình **1D CNN (1D Convolutional Neural Network)**.

---

## 1. Thông tin tổng quan (General Information)
* **Định dạng file:** CSV (Comma-Separated Values).
* **Số lượng mẫu:** Phụ thuộc vào quá trình thu thập thực tế.
* **Độ chính xác:** Tối đa 10 chữ số thập phân (Precision 10).
* **Phương pháp chuẩn hóa:** MinMaxScaler (Tất cả giá trị nằm trong khoảng [0, 1]).
* **Mục tiêu dự báo (Target):** Cột `label`.

---

## 2. Danh mục đặc trưng (Feature Dictionary)

| STT | Tên đặc trưng | Nhóm | Mô tả chi tiết |
|:---:|:---|:---:|:---|
| 1 | `hour_sin` | Thời gian | Thành phần Sine của giờ lấy mẫu (Biến đổi lượng giác). |
| 2 | `hour_cos` | Thời gian | Thành phần Cosine của giờ lấy mẫu (Biến đổi lượng giác). |
| 3 | `location_id` | Metadata | Mã số hóa của địa điểm lấy mẫu (Digitized Location). |
| 4 | `temp_smooth` | Cảm biến | Nhiệt độ đã lọc nhiễu bằng Median Filter. |
| 5 | `hum_smooth` | Cảm biến | Độ ẩm đã lọc nhiễu bằng Median Filter. |
| 6 | `temp_gradient`| Động lực | Tốc độ thay đổi nhiệt độ (Đạo hàm bậc nhất theo thời gian). |
| 7 | `hum_gradient` | Động lực | Tốc độ thay đổi độ ẩm (Đạo hàm bậc nhất theo thời gian). |
| 8 | `temp_std` | Thống kê | Độ lệch chuẩn trượt của nhiệt độ (Độ biến động). |
| 9 | `hum_std` | Thống kê | Độ lệch chuẩn trượt của độ ẩm (Độ biến động). |
| 10 | `temp_fft` | Tần số | Năng lượng phổ FFT của nhiệt độ (Đặc trưng miền tần số). |
| 11 | `hum_fft` | Tần số | Năng lượng phổ FFT của độ ẩm (Đặc trưng miền tần số). |
| 12 | **`label`** | **Mục tiêu** | **0: Bình thường | 1: Bất thường (Cảnh báo)** |

---

## 3. Giải thích kỹ thuật (Technical Insights)

### 3.1. Cyclical Time Encoding (`hour_sin`, `hour_cos`)
Sử dụng hàm $Sin$ và $Cos$ để mã hóa thời gian giúp mô hình AI nhận diện được tính liên tục của chu kỳ 24 giờ. Điều này giúp tránh việc mô hình hiểu lầm mốc 23:59 và 00:00 là hai điểm xa nhau.

### 3.2. Gradients (Tốc độ biến thiên)
Đặc trưng này cung cấp thông tin về "độ dốc" của dữ liệu. 
* **Ứng dụng:** Giúp 1D CNN phát hiện các sự cố cháy nổ (nhiệt độ tăng cực nhanh trong thời gian ngắn) hiệu quả hơn so với chỉ dùng giá trị nhiệt độ thô.

### 3.3. Rolling Standard Deviation (Độ lệch chuẩn trượt)
Đo lường mức độ "nhiễu" hoặc sự bất ổn định của tín hiệu cảm biến trong một cửa sổ trượt (10 mẫu). Sự dao động bất thường thường là dấu hiệu tiền đề của các sự cố hỏng hóc hoặc chập điện.

### 3.4. FFT Spectral Energy (Năng lượng phổ FFT)
Chuyển đổi dữ liệu từ miền thời gian sang miền tần số. 
* **Ý nghĩa:** Giúp mô hình lọc bỏ các nhiễu trắng (tần số cao) và tập trung vào các tín hiệu vật lý thực sự (tần số thấp), từ đó tăng độ chính xác và giảm báo động giả.

---

## 4. Cấu hình huấn luyện (Training Suggestion)

Để khai thác tốt nhất bộ dữ liệu này cho mạng 1D CNN, khuyến nghị cấu trúc đầu vào như sau:

* **Input Shape:** `(samples, window_size, 11)`
  * `samples`: Số lượng khối dữ liệu.
  * `window_size`: Độ dài chuỗi (ví dụ: 10-20 mẫu liên tiếp).
  * `11`: Số lượng đặc trưng đầu vào (không bao gồm nhãn).
* **Loss Function:** `binary_crossentropy` (phù hợp cho bài toán phân loại 0/1).
* **Optimizer:** `Adam` hoặc `RMSprop`.