# SVDD với nhân Mahalanobis

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

Mạng cảm biến không dây · Đánh giá dữ liệu lưu trữ bằng Python

Trích dẫn phương pháp

[Anomaly detection in wireless sensor networks via support vector data description with Mahalanobis kernels and discriminative adjustment](https://ieeexplore.ieee.org/abstract/document/8108030). 2017 4th NAFOSTED Conference on Information and Computer Science, pp. 7-12. IEEE, 2017.

## Bảng kết quả

Sau khi tải hoặc sao chép kho mã, mở [bảng kết quả](docs/results-dashboard.html) trong trình duyệt. Trang hoạt động ngoại tuyến. Chọn **Tiếng Việt** trong trình đơn ở đầu trang.

![Bảng kết quả](docs/images/interface.webp)

Mã Python dùng nhân Gauss sau khi làm trắng bằng ma trận hiệp phương sai co rút. Với nhân có đường chéo không đổi, bài toán đối ngẫu chuẩn hóa của SVM một lớp cho trọng số SVDD. Mã tính trực tiếp bình phương khoảng cách trong không gian đặc trưng. Độ rộng nhân được chọn theo khoảng cách trên dữ liệu bình thường. Phiên bản này không tái tạo chính xác từng bước điều chỉnh phân biệt của MATLAB gốc.

Mỗi cảm biến có một khối riêng 20% để xác định ngưỡng bằng phân vị mẫu hữu hạn, không sử dụng nhãn kiểm thử. Dữ liệu có 3.000 quan sát để khớp mô hình, 16.438 để hiệu chuẩn và 13.955 để kiểm thử có nhãn.

Lần chạy mới bằng Python. Các lớp trong dữ liệu kiểm thử đã lưu dễ phân tách khác thường. Hiệu năng cảm biến trong tương lai vẫn cần được kiểm chứng. Chưa có kiểm toán độc lập về sự chồng lấn giữa mẫu huấn luyện và kiểm thử trước đây.

Véc-tơ hỗ trợ của mô hình đã lưu và các quan sát kiểm thử có nhãn. Phần hiển thị này không tái dựng bộ phân loại MATLAB gốc.

## Tái lập kết quả

```bash
python -m pip install -r python/requirements.txt
python python/detector.py --output python/results
cd python && python -m unittest -v test_detector
```

[Kết quả Python](python/results/summary.json) · [Đường cong ROC và đường cong precision–recall](python/results/benchmark.png) · [Dữ liệu MATLAB đã lưu](docs/images/saved-model-inspection.png)
