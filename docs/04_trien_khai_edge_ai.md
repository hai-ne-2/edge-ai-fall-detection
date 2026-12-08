# 04 — Triển khai Edge AI trên ESP32-S3

## Phạm vi

Repository chỉ chứa firmware `ESP32_10_RealTime_AI` chạy offline, tập trung vào AI và suy luận nhúng; không chứa Backend, Frontend hoặc cấu hình mạng của đồ án nhóm. Firmware tích hợp ESP32_11 được kiểm thử ở hệ thống nhóm nhưng không phân phối trong repository này.

## Cấu hình và chuẩn bị

- ESP32-S3 N16R8, Flash 16 MB, PSRAM 8 MB; bật PSRAM tương ứng phần cứng trong Arduino IDE.
- MPU6050 giao tiếp I2C (SDA GPIO8, SCL GPIO9), dải ±16g và ±2000 độ/giây, 200 Hz.
- Model `artifacts/deployment/random_forest/fall_rf_v1.bin`, 1.453.084 byte, lưu ở đường dẫn `/fall_rf_v1.bin` trên LittleFS. File manifest chứa SHA256 và scaler.
- Sketch không tải model qua mạng, không tự format và không tự nạp model từ máy tính. Cần nạp file model vào phân vùng LittleFS bằng phương thức phù hợp board/partition trước khi chạy; thao tác nạp filesystem trên board mới chưa được kiểm thử trong gói review này. Nếu đã có model đúng SHA256 trong Flash, giữ nguyên partition và không bật xóa toàn bộ Flash khi upload sketch. Sao lưu trước khi thao tác với filesystem.
- Mở đúng sketch `firmware/ESP32_10_RealTime_AI/ESP32_10_RealTime_AI.ino`, Serial Monitor 115200. Cấu hình đã sử dụng trong quá trình phát triển: No OTA (2 MB APP/2 MB SPIFFS), USB CDC on boot Enabled; xác nhận phân vùng và PSRAM phù hợp board thực tế.

## Khởi động và suy luận

Firmware kiểm tra SHA256, nạp model vào PSRAM, kiểm tra hai cửa sổ tổng hợp, khởi tạo IMU, warm-up 120 giây rồi hiệu chuẩn/kiểm chứng gyro với hai khối độc lập 6.000 mẫu. Đặt cảm biến đứng yên khoảng ba phút tới `AI READY`. Hệ số hiệu chuẩn accelerometer gắn với cảm biến đã dùng; cần hiệu chuẩn lại khi thay cảm biến. Ánh xạ trục đồng nhất hiện là cấu hình ứng viên, chưa xác nhận đầy đủ so với SisFall.

Dữ liệu vật lý được chuẩn hóa theo scaler Train. Ring buffer nhận cửa sổ 200 mẫu, bước trượt 100; 34 đặc trưng tính với tích lũy float64 và kết quả float32. Runtime C duyệt 150 cây, so sánh với threshold 0,3224545942621212. Khi lỗi I2C hoặc khoảng lấy mẫu quá 7,5 ms, firmware reset ring buffer để tránh tạo cửa sổ chứa khoảng trống. Xem `WIN`, `hz`, `gaps`, `i2c`, `drops`, `feat_us`, `rf_us`, `score` trên Serial Monitor.

## Kiểm chứng

Chạy từ thư mục gốc trên Linux:

```bash
python -m unittest discover -s tests -v
bash tests/run_edge_smoke.sh
```

Khi đóng gói, 10 unit test và smoke test C/C++ đều PASS trên host; smoke test có 2 cửa sổ, sai số đặc trưng 0, score mỗi cửa sổ 0,15022870225542742. Đây là kiểm thử nhỏ bằng dữ liệu tổng hợp, không thay cho kiểm chứng 24.600 cửa sổ hoặc kiểm thử phần cứng. Báo cáo [validation binary](../artifacts/deployment/random_forest/fall_rf_v1.validation.json) ghi nhận 24.600/24.600 nhãn khớp và sai số score bằng 0 với đặc trưng đã tính sẵn. Theo log thử nghiệm ESP32 trước đây trong đồ án, RF trên ESP32 cũng khớp Python trên 24.600 cửa sổ đặc trưng tính sẵn. Gói này không chứa log toàn bộ phép thử ESP32 hoặc firmware serial `RF_READY` chuyên dụng; script `validate_esp32_rf.py` không chạy trực tiếp với ESP32_10.

## Hạn chế

Chưa có tập kiểm thử MPU6050 thực tế có nhãn đủ lớn để định lượng độ chính xác. Không cố tình cho người thật té ngã để kiểm thử. Thời gian feature extraction và inference không phải tổng độ trễ cảnh báo. Không sử dụng nguyên mẫu như thiết bị bảo đảm an toàn độc lập.

## Ghi chú dữ liệu thực nghiệm

Các JSON đánh giá công khai đã thay đường dẫn tuyệt đối trên máy phát triển bằng `<PROJECT_ROOT>`, giữ nguyên chỉ số. SHA256 lịch sử của các JSON gốc không áp dụng cho bản đã ẩn đường dẫn. Model và manifest giữ nguyên; để chạy lại quy trình strict validation cần checkpoint, scaler và báo cáo threshold gốc đúng checksum. Các script export phiên bản trước được giữ lại để trình bày quá trình phát triển; bản binary FALLRF-v1 là bản dùng trên firmware này.
