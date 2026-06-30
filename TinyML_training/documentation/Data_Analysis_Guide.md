# Tài liệu Hướng dẫn Phân tích Dữ liệu huấn luyện mô hình (1D CNN Sensor Data)

Tài liệu này giải thích ý nghĩa của các đặc trưng đã trích xuất và cách đánh giá chất lượng dữ liệu dựa trên các biểu đồ được tạo ra.

## 1. Các biểu đồ chính và Ý nghĩa

### 1.1. Temperature Trend & Anomaly Highlights
* **Mô tả:** Hiển thị diễn biến nhiệt độ theo thời gian, các vùng màu đỏ là nơi nhãn (label) bằng 1.
* **Mục tiêu AI:** Kiểm tra xem nhãn có khớp với biến động vật lý không. 
* **Dấu hiệu tốt:** Vùng đỏ xuất hiện ngay khi đường biểu diễn nhiệt độ dốc lên hoặc có biến động mạnh.

### 1.2. Correlation Heatmap (Ma trận tương quan)
* **Mô tả:** Thể hiện mối quan hệ tuyến tính giữa các đặc trưng (từ -1 đến 1).
* **Mục tiêu AI:** Xác định đặc trưng nào "đắt giá" nhất.
* **Dấu hiệu tốt:** Cột `label` có độ tương quan cao (> 0.5 hoặc < -0.5) với các cột `temp_gradient` hoặc `temp_std`.

### 1.3. Distribution Analysis (Boxplots)
* **Mô tả:** So sánh phân phối giá trị giữa mẫu Bình thường (0) và Bất thường (1).
* **Mục tiêu AI:** Kiểm tra tính "phân tách" của dữ liệu.
* **Dấu hiệu tốt:** Hộp (Box) của nhãn 0 và nhãn 1 không nằm đè lên nhau. Khoảng cách giữa hai trung vị (median) càng xa, AI càng dễ học.

### 1.4. FFT Spectral Energy
* **Mô tả:** Thể hiện mức độ nhiễu và năng lượng tần số.
* **Mục tiêu AI:** Giúp CNN nhận diện các tín hiệu dao động nhanh (chập cháy, nhiễu điện).

## 2. Quy trình phân tích kết quả (Step-by-Step)

1.  **Kiểm tra độ cân bằng:** Xem tỉ lệ nhãn 0 và 1. Nếu nhãn 1 quá ít (< 5%), mô hình sẽ bị thiên kiến (bias).
2.  **Xác định đặc trưng chủ chốt:** Dựa vào Heatmap, chọn ra 3 đặc trưng có tương quan với `label` cao nhất.
3.  **Đánh giá độ nhiễu:** Nếu biểu đồ FFT có quá nhiều gai nhọn ở vùng bình thường, cần xem lại bộ lọc Median Filter trong code tiền xử lý.
4.  **Kiểm tra tính chu kỳ:** Biểu đồ Sine/Cosine phải tạo thành hình tròn khép kín. Nếu bị méo, dữ liệu thời gian (timestamp) có thể bị gián đoạn.