# Hệ thống phát hiện té ngã bằng Edge AI (Edge AI Fall Detection)

Dự án xây dựng pipeline phát hiện té ngã từ tín hiệu cảm biến quán tính (IMU), từ tiền xử lý dữ liệu SisFall, huấn luyện và đánh giá mô hình đến triển khai Random Forest thời gian thực trên ESP32-S3.

## 1. Bối cảnh dự án và đóng góp cá nhân

Repository này trình bày **phần đóng góp cá nhân về AI và Edge AI trong đồ án nhóm tại trường: AIoT-Based Fall Detection System** (Hệ thống phát hiện té ngã ứng dụng AIoT).

Vai trò của tôi: **AI Developer — Machine Learning & Edge AI**.

Phạm vi công việc:

- Phân tích và chuẩn bị dữ liệu SisFall; xây dựng pipeline tiền xử lý tín hiệu IMU.
- Thiết kế đặc trưng, huấn luyện, so sánh và đánh giá các mô hình Machine Learning/Deep Learning.
- Lựa chọn ngưỡng phân loại trên tập Validation, kiểm thử trên tập Test độc lập theo người tham gia.
- Chuyển đổi mô hình Random Forest sang định dạng nhị phân và triển khai suy luận bằng runtime C trên ESP32-S3.
- Kiểm chứng tính tương đương Python–C/C++ và thực nghiệm xử lý tín hiệu thời gian thực.

Backend, Frontend và thiết kế phần cứng do các thành viên khác phụ trách không thuộc phạm vi repository này. Nguyên mẫu tích hợp của nhóm đã được kiểm thử riêng; source công khai ở đây tập trung vào phân hệ AI hoạt động offline.

## 2. Kết quả nổi bật

| Hạng mục | Kết quả |
|---|---:|
| Accuracy trên SisFall Test | 98,99% |
| Recall lớp FALL trên SisFall Test | 95,63% |
| F1-score lớp FALL trên SisFall Test | 85,07% |
| Kiểm chứng RF Python–C trên Validation | 24.600/24.600 nhãn trùng khớp, sai số score bằng 0 |
| Tần số lấy mẫu IMU | 200 Hz |
| Kích thước mô hình nhị phân | 1.453.084 byte (1,39 MiB) |
| Trích xuất đặc trưng + suy luận trên một cửa sổ FALL thực nghiệm | 13,182 ms |

Các chỉ số Accuracy, Recall và F1 được tính theo cửa sổ trên SisFall, **không phải độ chính xác đo trên thiết bị MPU6050 thực tế**. Thời gian 13,182 ms chỉ là thời gian tính toán của một cửa sổ đã thử, không bao gồm thời gian thu dữ liệu, cảnh báo hay giao tiếp mạng.

## 3. Kiến trúc pipeline

```mermaid
flowchart TD
    A["SisFall: tín hiệu IMU và nhãn theo thời gian"] --> B["Chia tập theo người; chuẩn hóa chỉ fit trên Train"]
    B --> C["Cửa sổ trượt và gán nhãn nhị phân"]
    C --> D["34 đặc trưng"]
    C --> E["CNN1D"]
    D --> F["Random Forest / SVM"]
    E --> G["Chọn ngưỡng trên Validation"]
    F --> G
    G --> H["Đánh giá trên Test độc lập"]
    G --> I["Chuyển đổi Random Forest"]
    I --> J["FALLRF-v1 binary và runtime C"]
    K["MPU6050: 200 Hz"] --> L["Hiệu chuẩn, chuẩn hóa, ring buffer"]
    L --> M["34 đặc trưng"]
    J --> N["Suy luận trên ESP32-S3"]
    M --> N
    N --> O["FALL hoặc NOT FALL"]
```

### Cấu hình dữ liệu và mô hình

- Dữ liệu sáu kênh: ba trục gia tốc và ba trục vận tốc góc, tần số 200 Hz.
- Chia tập độc lập theo người tham gia: 26 người Train, 6 người Validation, 6 người Test.
- Chuẩn hóa theo thống kê Train; cửa sổ 200 mẫu (1 giây), bước trượt 100 mẫu (0,5 giây).
- Vector 34 đặc trưng cho Random Forest và SVM; CNN1D nhận tensor tín hiệu 200 × 6.
- Random Forest gồm 150 cây; ngưỡng phân loại đã khóa: `0.3224545942621212`.

![So sánh cấu hình cửa sổ trượt](results/02_window_configuration_comparison.png)

## 4. Đánh giá mô hình

Kết quả thực nghiệm đã lưu trên tập **SisFall Test theo cửa sổ**, gồm 24.411 cửa sổ, trong đó 733 cửa sổ FALL. Ngưỡng phân loại được chọn trên Validation, không chọn bằng Test. Xem [báo cáo đánh giá gốc](artifacts/evaluation/final_test_evaluation.json).

| Mô hình | Accuracy | Precision FALL | Recall FALL | F1 FALL | AP |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | **98,99%** | **76,61%** | 95,63% | **85,07%** | **96,24%** |
| Linear SVM | 98,65% | 70,24% | 95,63% | 80,99% | 93,88% |
| RBF SVM | 98,73% | 71,21% | **96,86%** | 82,08% | 82,46% |
| CNN1D | 98,77% | 72,41% | 95,23% | 82,26% | 94,23% |

Ma trận nhầm lẫn Random Forest:

| Thực tế / Dự đoán | NOT FALL | FALL |
|---|---:|---:|
| NOT FALL | 23.464 (TN) | 214 (FP) |
| FALL | 32 (FN) | 701 (TP) |

Random Forest được chọn vì có F1, Precision và AP cao nhất trong bốn mô hình đã thử; RBF SVM có Recall cao hơn. Xem [tài liệu kết quả thực nghiệm](docs/03_ket_qua_m3.md) để biết thêm phương pháp đánh giá theo sự kiện và các giới hạn.

## 5. Cấu trúc repository

```text
edge-ai-fall-detection/
├── artifacts/
│   ├── deployment/       # Model RF, manifest, báo cáo kiểm chứng
│   └── evaluation/       # Kết quả đánh giá và benchmark
├── data/                 # Hướng dẫn chuẩn bị dữ liệu
├── docs/                 # Tài liệu kỹ thuật tiếng Việt
├── firmware/             # Firmware Edge AI offline trên ESP32-S3
├── results/              # Biểu đồ phân tích dữ liệu
├── scripts/
│   ├── data/             # Chuẩn bị và kiểm chứng dữ liệu
│   ├── training/         # Huấn luyện bốn mô hình
│   ├── evaluation/       # Chọn ngưỡng, đánh giá và benchmark
│   └── deployment/       # Export mô hình, runtime C, kiểm chứng
├── src/                  # Các module Python dùng chung
├── tests/                # Unit test và smoke test C/C++
├── .gitignore
├── requirements.txt
└── README.md
```

## 6. Kiểm thử nhanh (không cần dataset)

Trên Linux, cần Python và NumPy để chạy unit test; GCC/G++, `sha256sum` để chạy smoke test C/C++.

```bash
python -m unittest discover -s tests -v
bash tests/run_edge_smoke.sh
```

Kết quả kiểm tra khi đóng gói: 10/10 unit test đạt; SHA256 model trùng manifest; smoke test hai cửa sổ tổng hợp đạt, sai số đặc trưng tối đa bằng 0. Smoke test dùng pipeline và runtime của firmware trên host, không thay thế phép kiểm chứng đầy đủ 24.600 cửa sổ hoặc thử nghiệm ESP32 thực tế.

## 7. Huấn luyện và tái lập thực nghiệm

Báo cáo gốc ghi nhận Python 3.12.3 và các phiên bản thư viện trong `requirements.txt`. Chưa kiểm chứng khả năng cài đặt mới toàn bộ các phiên bản này. PyTorch được dùng trên CPU; lựa chọn bản cài phù hợp nền tảng.

Tải SisFall và bộ nhãn theo thời gian riêng theo [hướng dẫn dữ liệu](data/README.md). Repo không chứa dataset gốc, tensor đã xử lý hoặc checkpoint huấn luyện Python.

Để chạy lại thí nghiệm, hãy sử dụng một bản sao riêng và lưu các kết quả đánh giá, triển khai lịch sử ở nơi khác trước khi chạy, vì các script gốc có cơ chế từ chối ghi đè artifact. Sau khi đặt dataset đúng thư mục, chạy các lệnh từ thư mục gốc:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scripts.data.prepare_data --output-dir data/processed/m2_w200_s100
python -m scripts.data.prepare_final_binary_labels
python -m scripts.data.verify_final_pipeline
python -m scripts.training.train_random_forest
python -m scripts.training.prepare_svm_scaler
python -m scripts.training.train_linear_svm
python -m scripts.training.train_rbf_svm_local
python -m scripts.training.train_cnn1d
python -m scripts.evaluation.analyze_validation_thresholds
python -m scripts.evaluation.evaluate_events_validation
python -m scripts.evaluation.evaluate_final_test
```

Đây là các lệnh thực nghiệm gốc, chưa xác nhận tái lập thành công toàn bộ quy trình trên môi trường mới. Một số script kiểm tra nghiêm ngặt số lượng mẫu, checkpoint, checksum và ngưỡng đã khóa, nên có thể dừng nếu kết quả huấn luyện hoặc môi trường khác bản gốc.

- `pack_fall_rf.py`: xuất checkpoint RF đã khóa sang định dạng nhị phân.
- `validate_fall_rf_bin.py`: đối chiếu suy luận từ binary và checkpoint Python.
- `validate_esp32_rf.py`: yêu cầu firmware kiểm chứng serial phiên bản trước với giao thức `RF_READY`, không có trong repo này. Không chạy trực tiếp với firmware real-time được cung cấp.

Tham khảo tùy chọn `--help` của từng script và [tài liệu triển khai Edge AI](docs/04_trien_khai_edge_ai.md).

## 8. Triển khai Edge AI trên ESP32-S3

Firmware: [`ESP32_10_RealTime_AI`](firmware/ESP32_10_RealTime_AI).

| Thành phần | Cấu hình |
|---|---|
| Vi điều khiển | ESP32-S3 N16R8, Flash 16 MB, PSRAM 8 MB |
| IMU | MPU6050, SDA GPIO8, SCL GPIO9 |
| Lấy mẫu | 200 Hz |
| Model | `fall_rf_v1.bin`, 150 cây, runtime C |
| Lưu trữ | LittleFS, nạp model vào PSRAM |
| Serial Monitor | 115200 baud |

Trước khi chạy firmware, cần nạp file model vào LittleFS tại `/fall_rf_v1.bin`. Upload sketch đơn thuần không cài model. Firmware kiểm tra SHA256, nạp model, tự kiểm tra pipeline và hiệu chuẩn gyro trước khi bắt đầu giám sát. Giữ cảm biến đứng yên khoảng ba phút lúc khởi động. Xem [hướng dẫn chi tiết](docs/04_trien_khai_edge_ai.md).

Trong log kiểm thử nguyên mẫu tích hợp của nhóm, thiết bị đạt khoảng 200 Hz; một cửa sổ FALL có thời gian trích xuất đặc trưng 9,781 ms và suy luận 3,401 ms. Sự kiện FALL được xác nhận và Backend phản hồi HTTP 201. Đây là minh chứng chức năng của hệ thống nhóm, không phải đo độ trễ cảnh báo toàn trình hoặc độ chính xác ngoài thực tế. Firmware tích hợp Backend và cảnh báo không được phân phối trong repo AI này.

## 9. Tài liệu kỹ thuật

- [01 — Dữ liệu và pipeline](docs/01_du_lieu_pipeline.md)
- [02 — Đặc trưng và mô hình](docs/02_dac_trung_va_mo_hinh.md)
- [03 — Kết quả thực nghiệm](docs/03_ket_qua_m3.md)
- [04 — Triển khai Edge AI](docs/04_trien_khai_edge_ai.md)
- [Hướng dẫn chuẩn bị dataset](data/README.md)

## 10. Hạn chế và nguồn gốc kết quả

Đây là nguyên mẫu học thuật, không phải thiết bị an toàn đã được chứng nhận. Tín hiệu SisFall và MPU6050 thực tế có thể khác nhau; ánh xạ trục còn cần xác minh, hệ số hiệu chuẩn phụ thuộc từng cảm biến. Cần bộ dữ liệu MPU6050 có nhãn riêng để đánh giá khả năng tổng quát hóa. Báo cáo kiểm chứng binary trên 24.600 cửa sổ dùng đặc trưng đã tính sẵn, không phải toàn bộ pipeline cảm biến vật lý.

Đường dẫn tuyệt đối trên máy phát triển trong một số JSON đánh giá đã được ẩn để công khai; chỉ số giữ nguyên nhưng checksum các JSON đã sửa khác bản gốc. Model và manifest giữ nguyên. Cần giữ các artifact gốc riêng để kiểm chứng nghiêm ngặt.

## 11. Tài liệu tham khảo và quyền sử dụng

- Sucerquia và cộng sự, [SisFall: A Fall and Movement Dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC5298771/), Sensors (2017).
- [SisFall Temporally Annotated](https://bitbucket.org/unipv_cvmlab/sisfalltemporallyannotated/src/master/).
- Breiman, Random Forests, Machine Learning (2001).

Repository không phân phối dataset gốc. Việc công khai model đã huấn luyện, biểu đồ dẫn xuất và source đồ án nhóm phụ thuộc quyền của các bên liên quan và điều khoản dataset. Bản chuẩn bị này chưa tuyên bố giấy phép phân phối riêng.
