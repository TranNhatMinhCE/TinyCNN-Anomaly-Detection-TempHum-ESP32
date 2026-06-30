# IoT Sensor Anomaly Detection Project

Dự án này xây dựng một quy trình thu thập, tiền xử lý và huấn luyện mô hình phát hiện bất thường từ dữ liệu cảm biến nhiệt độ và độ ẩm. Mục tiêu là chuyển dữ liệu cảm biến thô thành các đặc trưng có thể dùng cho mô hình học sâu, sau đó đánh giá và xuất mô hình dưới dạng TensorFlow Lite.

## Mục đích của dự án

- Thu thập dữ liệu cảm biến từ thiết bị IoT qua cổng serial.
- Tiền xử lý dữ liệu bằng các bước như làm mịn, tính gradient, độ lệch chuẩn trượt và năng lượng phổ FFT.
- Phân tích dữ liệu và tạo biểu đồ để kiểm tra chất lượng và tính phân tách của các đặc trưng.
- Huấn luyện mô hình 1D CNN trong các notebook và xuất mô hình sang định dạng TFLite.

## Cấu trúc thư mục

- data/
  - sensor_data_collecting.csv: dữ liệu thô thu thập từ cảm biến.
  - sensor_data_final_processed.csv: dữ liệu đã qua tiền xử lý và chuẩn hóa.
  - sensor_data_final_processed2.csv: biến thể dữ liệu đã xử lý khác (nếu có).

- scripts/
  - serial2csv_advanced.py: script thu thập dữ liệu từ cổng serial và ghi vào file CSV.
  - preprocessing.py: tạo các đặc trưng kỹ thuật cho mô hình và xuất tệp chuẩn hóa cho C++.
  - feature_and_preprocessing.py: script tiền xử lý phụ dùng cho quy trình thử nghiệm.
  - analyze_and_visualize.py: tạo báo cáo thống kê và các hình ảnh phân tích.
  - norm_params.h: tham số chuẩn hóa được sinh tự động từ dữ liệu.

- notebooks/
  - trainingv1.ipynb, trainingv2.ipynb: notebook huấn luyện và thử nghiệm mô hình.

- models/
  - model.tflite: mô hình đã xuất ra định dạng TensorFlow Lite.
  - model_data.h: dữ liệu mô hình dành cho triển khai nhúng.

- documentation/
  - Data_Analysis_Guide.md: hướng dẫn đọc và đánh giá các biểu đồ phân tích.
  - Dataset_Specifications.md: mô tả chi tiết các cột đặc trưng trong dữ liệu đã xử lý.

- plots/ và analysis_plots/
  - thư mục chứa các biểu đồ được sinh ra từ quá trình phân tích.

- requirements.txt
  - danh sách các gói Python cần thiết để chạy dự án.

## Luồng dữ liệu

1. Thu thập dữ liệu từ cảm biến bằng script serial2csv_advanced.py.
2. Tiền xử lý dữ liệu bằng preprocessing.py để tạo các đặc trưng như:
   - temp_smooth, hum_smooth
   - temp_gradient, hum_gradient
   - temp_std, hum_std
   - temp_fft, hum_fft
3. Chạy analyze_and_visualize.py để kiểm tra phân phối, tương quan và mức độ phân tách của dữ liệu.
4. Sử dụng các notebook trong notebooks/ để huấn luyện mô hình và xuất kết quả sang models/.

## Cài đặt môi trường

Trên Windows PowerShell:

```powershell
cd d:\study\252\IoT\BTL\pythonscript
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Quick Start

Quy trình chạy từ đầu:

1. Tạo và kích hoạt môi trường ảo.
2. Cài đặt các gói từ requirements.txt.
3. Chạy script thu thập dữ liệu để tạo file CSV ban đầu.
4. Chạy preprocessing.py để tạo các đặc trưng.
5. Chạy analyze_and_visualize.py để xem biểu đồ và thống kê.
6. Mở notebook trong thư mục notebooks/ để huấn luyện mô hình.

## Chạy dự án

### 1. Thu thập dữ liệu

```powershell
cd scripts
..\.venv\Scripts\python.exe serial2csv_advanced.py
```

### 2. Tiền xử lý dữ liệu

```powershell
cd scripts
..\.venv\Scripts\python.exe preprocessing.py
```

### 3. Phân tích và trực quan hóa

```powershell
cd scripts
..\.venv\Scripts\python.exe analyze_and_visualize.py
```

### 4. Huấn luyện mô hình

Mở notebook trong thư mục notebooks/ để chạy quá trình huấn luyện và xuất mô hình.

## Ghi chú quan trọng

- Dữ liệu thô và dữ liệu đã xử lý nằm ở thư mục data/.
- Các file trong models/ là sản phẩm sau khi huấn luyện và có thể dùng cho triển khai trên thiết bị nhúng.
- Documentation cung cấp thêm thông tin về ý nghĩa của từng đặc trưng và cách đọc kết quả phân tích.
