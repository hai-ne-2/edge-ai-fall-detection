# Dữ liệu SisFall và pipeline M2.6

Tài liệu này trình bày quá trình chuẩn bị dữ liệu cho bài toán phát hiện té ngã, từ kiểm tra bộ dữ liệu SisFall, phân tích nhãn theo thời gian đến xây dựng pipeline M2.6. Dữ liệu đầu ra được sử dụng thống nhất để huấn luyện và đánh giá các mô hình ở M3.

Bài toán cuối cùng là **phân loại nhị phân** với hai nhãn: **NOT FALL (0)** và **FALL (1)**. Các số liệu thống kê trong tài liệu được tổng hợp từ dữ liệu và artifact của đồ án, không phải tất cả đều là số liệu công bố trong bài báo SisFall gốc.

## 1. Nguồn dữ liệu và kiểm tra ban đầu (M0)

### 1.1. Bộ dữ liệu SisFall

Đồ án sử dụng **SisFall**, bộ dữ liệu ghi lại chuyển động của người tham gia bằng các cảm biến đặt ở vùng eo. Dữ liệu gồm **38 người (subject)**: 23 người trẻ, ký hiệu `SA01–SA23`, và 15 người lớn tuổi, ký hiệu `SE01–SE15`.

Các tình huống được ghi nhận gồm **19 hoạt động sinh hoạt hằng ngày** (`D01–D19`) và **15 kiểu té ngã mô phỏng** (`F01–F15`). Tín hiệu được lấy mẫu ở tần số **200 Hz**, tức mỗi giây ghi 200 mẫu. Bộ dữ liệu gốc hiện có **4.505 record**: 2.707 record Dxx và 1.798 record Fxx. Mỗi record là một lần ghi hoạt động, được lưu thành một file riêng.

Cần phân biệt **loại hoạt động của record** với **nhãn ở từng thời điểm**. Chẳng hạn, file Fxx mô tả một tình huống té ngã nhưng vẫn có thể chứa những khoảng người tham gia đứng chuẩn bị hoặc đã kết thúc động tác. Vì vậy, không thể gán FALL cho tất cả các mẫu chỉ dựa vào tên file.

### 1.2. Hai nguồn dữ liệu được sử dụng

| Nguồn | Thư mục | Nội dung |
|---|---|---|
| SisFall gốc | `SisFall_dataset/SisFall_dataset/` | Tín hiệu cảm biến gồm 9 kênh từ hai cảm biến gia tốc và một cảm biến vận tốc góc |
| Temporal annotations | `SisFall_enhanced/SisFall_temporally_annotated/` | Nhãn theo từng mẫu: `BKG = 0`, `ALERT = 1`, `FALL = 2` |

SisFall gốc cung cấp tín hiệu chuyển động, còn **temporal annotations** giúp xác định khoảng thời gian tương ứng với BKG, ALERT hoặc FALL. Bộ nhãn này do **Musci và cộng sự** bổ sung trong nghiên cứu sau đó; nó không phải nhãn thời gian có sẵn khi SisFall được công bố ban đầu.

Trong đó, `BKG` biểu thị hoạt động nền, `ALERT` biểu thị đoạn chuyển động được đánh dấu cảnh báo, còn `FALL` là đoạn được gán nhãn té ngã. Đây là **nhãn tham chiếu cho thí nghiệm**: ranh giới bắt đầu và kết thúc sự kiện có thể có sai lệch, và video minh họa hoạt động không đồng nghĩa với video đồng bộ của từng record. Nhãn BKG xuất hiện sau FALL cũng không đủ để khẳng định người tham gia đã an toàn trong thực tế.

Các nguồn được dùng để đối chiếu thông tin gồm:

- Angela Sucerquia, José David López và Jesús Francisco Vargas-Bonilla (2017), [*SisFall: A Fall and Movement Dataset*](https://pmc.ncbi.nlm.nih.gov/articles/PMC5298771/).
- Mirto Musci và cộng sự (2018), [*Online Fall Detection using Recurrent Neural Networks*](https://arxiv.org/abs/1804.04976).
- [Repository SisFall Temporally Annotated](https://bitbucket.org/unipv_cvmlab/sisfalltemporallyannotated/src/master/). Bộ nhãn local đã được kiểm tra với commit `ca6b6dad334bd95c3b7122fcdd86af247421cb07`.
- Tài liệu đi kèm: [Readme.txt](../SisFall_dataset/SisFall_dataset/Readme.txt), [Supplementary.pdf](../SisFall_dataset/SisFall_dataset/Supplementary.pdf) và [bài báo PDF được lưu trong dự án](../SisFall_dataset/sensors-17-00198.pdf). File [report.pdf](../report.pdf) là tài liệu yêu cầu đồ án, không phải nguồn kết quả thực nghiệm.

### 1.3. Kiểm tra tính hợp lệ của dữ liệu

Trước khi xử lý, các file cảm biến được ghép với temporal annotations dựa trên **thư mục subject và tên file**. Cách ghép này tránh nhầm lẫn giữa những record có tên tương tự nhưng thuộc người tham gia khác nhau.

Quá trình kiểm tra phát hiện **6 record không đủ điều kiện sử dụng**:

- Năm file `SA15/D17_SE15_R01.txt` đến `SA15/D17_SE15_R05.txt` không có annotation tương ứng; mã subject trong tên file cũng không khớp với thư mục.
- File `SE15/D17_SE15_R01.txt` có **4.999 mẫu cảm biến** nhưng **5.000 nhãn**. Do không xác định được vị trí mẫu bị thiếu, toàn bộ record được loại để tránh ghép lệch tín hiệu và nhãn.

Sau bước này, dữ liệu hợp lệ còn **4.499 cặp sensor–annotation**, gồm **2.701 record Dxx** và **1.798 record Fxx**. Các file gốc không bị cắt, bổ sung mẫu hay chỉnh sửa. Danh sách cặp hợp lệ được lưu tại records_manifest.csv.gz (`../data/processed/m2_w200_s100/records_manifest.csv.gz`, tạo lại khi chạy pipeline); các trường hợp bị loại và lý do được ghi trong excluded_records.csv (`../data/processed/m2_w200_s100/excluded_records.csv`, tạo lại khi chạy pipeline).

## 2. Tín hiệu cảm biến và phân tích nhãn (M1)

### 2.1. Các kênh cảm biến được chọn

Mỗi mẫu SisFall gốc có **9 kênh**. Theo phạm vi đồ án, pipeline chỉ sử dụng sáu kênh đầu: ba trục gia tốc từ **ADXL345** và ba trục vận tốc góc từ **ITG3200**. Ba kênh của MMA8451Q vẫn được giữ trong dữ liệu gốc nhưng không đưa vào mô hình.

| Cột dữ liệu | Cảm biến | Kênh sử dụng | Chuyển đổi từ raw | Đơn vị sau chuyển đổi |
|---|---|---|---|---|
| 1–3 | ADXL345 | `ax, ay, az` | `raw / 256` | g |
| 4–6 | ITG3200 | `wx, wy, wz` | `raw / 14.375` | °/s |
| 7–9 | MMA8451Q | Không sử dụng | Giữ dữ liệu gốc | — |

Với ITG3200, file README của SisFall nêu công thức tổng quát `raw × 4000 / 65536`. Tuy nhiên, [datasheet ITG-3200 của TDK/InvenSense (Rev. 1.7)](https://product.tdk.com/system/files/dam/doc/product/sensor/mortion-inertial/gyro/data_sheet/itg-3200-datasheet.pdf) cho biết độ nhạy danh định là **14,375 LSB/(°/s)** ở dải đo ±2.000 °/s. Vì vậy, pipeline dùng công thức **`raw / 14.375`** theo thông số của cảm biến. Hệ số này được giữ nhất quán trong [source tiền xử lý](../src/fall_detection_data.py) và cấu hình M2 (`../data/processed/m2_w200_s100/preprocessing_config.json`, tạo lại khi chạy pipeline).

### 2.2. Phân bố nhãn theo thời gian

Sau khi ghép 4.499 cặp hợp lệ, tổng số mẫu có nhãn là **15.828.930**. Phân bố cụ thể như sau:

| Loại record | BKG | ALERT | FALL | Tổng mẫu |
|---|---:|---:|---:|---:|
| Dxx (2.701 record) | 10.270.822 | 163.676 | 718 | 10.435.216 |
| Fxx (1.798 record) | 5.028.787 | 221.834 | 143.093 | 5.393.714 |
| **Tổng** | **15.299.609** | **385.510** | **143.811** | **15.828.930** |
| **Tỷ lệ** | **96,656%** | **2,436%** | **0,909%** | **100%** |

Có thể thấy dữ liệu mất cân bằng rõ rệt: các mẫu FALL chỉ chiếm khoảng **0,91%** tổng số mẫu theo thời gian. Điều này cần được lưu ý khi xây dựng nhãn window và huấn luyện mô hình.

Nếu tính theo các **đoạn nhãn liên tục**, dữ liệu có **3.322 đoạn ALERT** (thời lượng trung vị 0,460 giây; tổng 1.927,550 giây) và **1.813 đoạn FALL** (trung vị 0,350 giây; tổng 719,055 giây; ngắn nhất 0,100 giây). Nhiều đoạn FALL khá ngắn, nên nếu chỉ gán nhãn một window theo lớp chiếm đa số mẫu thì một số sự kiện té ngã có thể bị bỏ sót.

Trong 1.813 đoạn FALL, có **1.213 đoạn bắt đầu ngay sau BKG** và **600 đoạn bắt đầu sau ALERT**. Như vậy, ALERT không phải trạng thái bắt buộc trước khi xuất hiện FALL.

### 2.3. Những trường hợp cần chú ý khi gán nhãn

Một điểm đáng chú ý là nhãn theo thời gian không phải lúc nào cũng trùng với tên hoạt động. Trong các record Dxx, có **638 record chứa ALERT** và **15 record chứa ít nhất một đoạn FALL** theo annotation. Chẳng hạn, `SA22/D11_SA22_R01.txt` thuộc nhóm hoạt động sinh hoạt nhưng vẫn có đoạn được gán FALL.

Các hoạt động D19, D18, D11 và D10 cũng có nhiều đoạn ALERT. Riêng D19 có **119/120 record** chứa ALERT, còn D18 có **120/120 record**. Record `SA01/D18_SA01_R01.txt` có ALERT nhưng không có FALL; đây là ví dụ cho thấy chuyển động đáng chú ý không đồng nghĩa với té ngã.

Ngược lại, khoảng **93,23% mẫu trong các record Fxx là BKG**. Record `SA01/F01_SA01_R01.txt` có trình tự BKG → ALERT → FALL → ALERT → BKG, trong khi `SA01/F05_SA01_R01.txt` có FALL xuất hiện mà không có ALERT ngay trước đó. Vì thế, pipeline sử dụng annotation ở từng mẫu để tạo nhãn, thay vì suy luận từ tiền tố Dxx/Fxx của file.

Các biểu đồ khảo sát đã được lưu trong `results/`:

- [Hoạt động D01](../results/01_SA01_D01_SA01_R01.png), [D18 có ALERT](../results/01_SA01_D18_SA01_R01.png) và [D11 có FALL](../results/01_SA22_D11_SA22_R01.png).
- [F01 có các trạng thái chuyển tiếp](../results/01_SA01_F01_SA01_R01.png) và [F05 không có ALERT ngay trước FALL](../results/01_SA01_F05_SA01_R01.png).
- [Phân bố nhãn](../results/01_label_distribution.png), [thời lượng các đoạn nhãn](../results/01_segment_duration.png) và [các ADL có nhiều ALERT](../results/01_top_adl_alert_duration.png).

## 3. Xây dựng dữ liệu M2 và M2.6

### 3.1. Luồng xử lý dữ liệu

Quá trình chuẩn bị dữ liệu được triển khai bằng Python theo luồng sau:

```text
SisFall_dataset/ + SisFall_enhanced/
        │
        ▼
scripts/data/prepare_data.py
        │
        ▼
M2: tín hiệu X, tỷ lệ nhãn, scaler, subject split, vị trí window
        │
        ▼
scripts/data/prepare_final_binary_labels.py
        │
        ▼
M2.6: nhãn nhị phân y, loss mask, sáu nhóm window, metadata, sự kiện FALL
        │
        ▼
FinalBinaryPipeline.load_split() → dữ liệu cho mô hình và đánh giá
```

Hai thư mục artifact chính là:

- **M2:** `data/processed/m2_w200_s100/` — lưu tensor tín hiệu đã chuẩn hóa `X`, tỷ lệ nhãn theo thời gian, scaler, cách chia subject và thông tin vị trí window.
- **M2.6:** `data/processed/m2_6_final_binary_all_windows_w200_s100/` — lưu nhãn nhị phân cuối cùng `y`, loss mask, metadata sáu nhóm và danh sách sự kiện FALL.

M2.6 được lưu dưới dạng **sidecar**, tức bổ sung nhãn và metadata mà **không sao chép lại tensor X** của M2. Hai thư mục được sử dụng cùng nhau khi nạp dữ liệu. M2 còn giữ một số nhãn/mask từ bước khảo sát trước đây, nhưng pipeline hiện hành chỉ dùng nhãn và mask của M2.6.

### 3.2. Chia Train, Validation và Test

Dữ liệu được chia **theo subject trước khi tạo window**, với seed **42**. Việc chia theo người tham gia giúp tránh trường hợp nhiều window có tín hiệu gần giống nhau của cùng một người xuất hiện đồng thời trong Train và Test, từ đó hạn chế *subject leakage*. Hai nhóm SA và SE được xáo trộn riêng để mỗi split đều có người trẻ và người lớn tuổi.

| Tập dữ liệu | Số subject | Danh sách subject |
|---|---:|---|
| Train | 26 | SA01, SA04, SA06, SA07, SA08, SA10, SA11, SA12, SA13, SA16, SA17, SA18, SA19, SA20, SA23, SE01, SE03, SE05, SE06, SE08, SE09, SE10, SE12, SE13, SE14, SE15 |
| Validation | 6 | SA03, SA05, SA15, SA22, SE04, SE11 |
| Test | 6 | SA02, SA09, SA14, SA21, SE02, SE07 |

Phân chia này được lưu trong split_subjects.json (`../data/processed/m2_w200_s100/split_subjects.json`, tạo lại khi chạy pipeline). Theo số record, Train gồm **1.849 Dxx và 1.198 Fxx**; Validation gồm **429 Dxx và 300 Fxx**; Test gồm **423 Dxx và 300 Fxx**.

### 3.3. Chuẩn hóa sáu kênh cảm biến

Sau khi chuyển raw sang **g** và **°/s**, pipeline tính mean và standard deviation riêng cho từng kênh bằng **10.770.174 mẫu thuộc các record Train**. Các thống kê được tính trước bước cắt window để mẫu ở phần chồng lấn không bị tính lặp khi fit scaler. Độ lệch chuẩn sử dụng `ddof=0`.

Với giá trị cảm biến $x$ của một kênh, giá trị chuẩn hóa được tính theo:

$$
z = \frac{x - \mu_{\text{Train}}}{\sigma_{\text{Train}}}
$$

Mean và std đã fit trên Train được áp dụng nguyên vẹn cho Validation và Test; **không fit scaler riêng cho hai tập này**.

| Kênh | Mean Train | Std Train | Đơn vị trước chuẩn hóa |
|---|---:|---:|---|
| ax | −0,000243 | 0,409213 | g |
| ay | −0,694078 | 0,585576 | g |
| az | −0,137112 | 0,488194 | g |
| wx | −1,098397 | 40,259047 | °/s |
| wy | 2,417725 | 33,132725 | °/s |
| wz | −0,368723 | 26,471728 | °/s |

Các giá trị trong bảng đã làm tròn sáu chữ số; scaler.json (`../data/processed/m2_w200_s100/scaler.json`, tạo lại khi chạy pipeline) lưu tham số đầy đủ. Sau chuẩn hóa, tensor `X` chứa các giá trị **z-score**, không còn mang đơn vị g hoặc °/s.

Quá trình tiền xử lý cũng kiểm tra độ dài record, dữ liệu NaN/Inf và các giá trị bất thường. Một số điểm chạm giới hạn cảm biến hoặc có trị tuyệt đối z-score lớn được ghi trong channel_diagnostics.csv (`../data/processed/m2_w200_s100/channel_diagnostics.csv`, tạo lại khi chạy pipeline) để theo dõi; pipeline **không tự ý loại bỏ hoặc cắt ngưỡng (clip)** các giá trị đó.

### 3.4. Chọn kích thước window

Vì mô hình cần nhận một đoạn tín hiệu thay vì từng mẫu riêng lẻ, dữ liệu được chia thành các **sliding window**. M2 đã khảo sát ba cấu hình, đều có tỷ lệ chồng lấn 50%:

| Window / stride | Số window Train / Validation / Test | Tỷ lệ event có ít nhất một window dương Train / Validation / Test |
|---|---|---|
| 100 / 50 mẫu (0,5 giây) | 212.105 / 49.995 / 49.605 | 100% / 100% / 100% |
| **200 / 100 mẫu (1 giây)** | **104.401 / 24.600 / 24.411** | **100% / 100% / 100%** |
| 400 / 200 mẫu (2 giây) | 50.549 / 11.903 / 11.814 | 92,80% / 87,21% / 93,33% |

Cấu hình cuối cùng là **window 200 mẫu, stride 100 mẫu**. Với tần số 200 Hz, mỗi window dài **1 giây** và một window mới bắt đầu sau **0,5 giây**. Lựa chọn này dựa trên Train/Validation: vẫn có ít nhất một window mang nhãn thật FALL giao với mỗi event, trong khi số window chỉ bằng khoảng một nửa so với cấu hình 100 mẫu. Window 400 mẫu làm mất khả năng bao phủ một số event ngắn.

Kết quả khảo sát cũng cho thấy quy tắc lấy **nhãn chiếm đa số** ở window 200 mẫu chỉ bao phủ **35,93% event Train** và **30,16% event Validation**. Đây là một lý do để dùng tỷ lệ FALL với ngưỡng thấp hơn trong bước M2.6. Test không được dùng để chọn window hoặc ngưỡng nhãn.

Chi tiết được lưu trong bảng so sánh window (`../data/processed/m2_w200_s100/window_config_comparison.csv`, tạo lại khi chạy pipeline), thống kê event coverage (`../data/processed/m2_w200_s100/fall_event_coverage.csv`, tạo lại khi chạy pipeline) và [biểu đồ lựa chọn window](../results/02_window_configuration_comparison.png), [phân bố nhãn window đã chọn](../results/02_selected_window_distribution.png). Không window nào vượt qua ranh giới giữa hai record.

## 4. Chính sách gán nhãn cuối cùng (M2.6)

### 4.1. Chuyển annotation ba lớp thành nhãn nhị phân

Annotation ban đầu gồm `BKG`, `ALERT` và `FALL`. Đối với mỗi window 200 mẫu, pipeline lưu tỷ lệ mẫu thuộc từng trạng thái. Trong đó:

$$
\text{fall\_fraction} = \frac{\text{số mẫu được gán FALL trong window}}{200}
$$

Nhãn nhị phân cuối cùng được xác định theo quy tắc:

```text
fall_fraction >= 0.10  → y = 1 (FALL)
fall_fraction <  0.10  → y = 0 (NOT FALL)
```

Ví dụ, window có **20/200 mẫu FALL** sẽ được gán nhãn `FALL`, còn window có **19/200 mẫu FALL** sẽ được gán `NOT FALL`. Đây là ngưỡng trên **tỷ lệ nhãn thời gian**, không phải ngưỡng gia tốc hay vận tốc góc.

ALERT không trở thành một lớp dự đoán riêng và cũng không tự động được tính là FALL. Đặc biệt, **mọi window Train đều tham gia huấn luyện** (`loss_mask=True`), kể cả những window có ALERT nhưng không có FALL.

### 4.2. Sáu nhóm window được lưu để phân tích

Để thuận tiện kiểm tra dữ liệu và phân tích lỗi, M2.6 chia window thành sáu nhóm không trùng lặp:

| Nhóm window | Train | Validation | Test | Nhãn cuối |
|---|---:|---:|---:|---:|
| Chỉ có BKG | 97.388 | 22.749 | 22.613 | 0 |
| Có ALERT, không có FALL | 3.653 | 1.003 | 957 | 0 |
| Có ALERT và FALL dưới 10% | 296 | 87 | 73 | 0 |
| Có FALL dưới 10%, không có ALERT | 158 | 34 | 35 | 0 |
| FALL từ 10% trở lên, có ALERT | 2.334 | 600 | 616 | 1 |
| FALL từ 10% trở lên, không có ALERT | 572 | 127 | 117 | 1 |

Nguồn: window_group_summary.csv (`../data/processed/m2_6_final_binary_all_windows_w200_s100/window_group_summary.csv`, tạo lại khi chạy pipeline).

Các window **có ALERT nhưng được gán nhãn 0** được giữ làm *hard negatives* — các ví dụ không té ngã nhưng dễ khiến mô hình nhầm lẫn. Số lượng nhóm này lần lượt là **3.949 (Train), 1.090 (Validation) và 1.030 (Test)**. Ví dụ, record `SA01/D18_SA01_R01.txt` có ba window ALERT không FALL; những trường hợp như vậy giúp mô hình học rằng chuyển động mạnh không nhất thiết là té ngã.

Ngoài ra, có **454/121/108 window** trên Train/Validation/Test chứa FALL nhưng `fall_fraction` nhỏ hơn 10%. Theo chính sách đã chọn, các window này vẫn mang nhãn NOT FALL. Chúng thường nằm ở biên sự kiện và có thể gây bất lợi khi mô hình dự đoán FALL sớm hoặc muộn hơn ranh giới annotation. Vì thế, metadata giữ lại thông tin này để phân tích lỗi về sau.

### 4.3. Vì sao sử dụng M2.6 thay cho chính sách cũ?

Trong giai đoạn khảo sát, phương án **A** loại các window chứa ALERT khỏi loss, kể cả một số window có nhãn FALL. Phương án **A2** giữ các window FALL đạt ngưỡng, nhưng chỉ dùng những window thuần BKG làm mẫu âm. Cả hai phương án đều bỏ qua nhiều ví dụ ALERT khó.

Chính sách **M2.6** được chọn để tận dụng **toàn bộ window**: các trường hợp đủ tỷ lệ FALL được gán nhãn dương, các trường hợp còn lại được gán nhãn âm, không cắt hay ghép lại timeline. M2.6 là chính sách được sử dụng trong các mô hình M3; những mask cũ còn nằm trong M2 chỉ có giá trị đối chiếu lịch sử.

### 4.4. Số lượng window và sự kiện FALL

| Tập dữ liệu | Tổng window | NOT FALL | FALL |
|---|---:|---:|---:|
| Train | 104.401 | 101.495 | 2.906 |
| Validation | 24.600 | 23.873 | 727 |
| Test | 24.411 | 23.678 | 733 |

Ngoài nhãn window, pipeline còn lưu từng **FALL event**: một đoạn nhãn FALL liên tục trong cùng record, có khoảng thời gian `start_sample, end_sample)` (bao gồm đầu, không bao gồm cuối). Danh sách này nằm trong [fall_events.csv.gz (`../data/processed/m2_6_final_binary_all_windows_w200_s100/fall_events.csv.gz`, tạo lại khi chạy pipeline).

Số event lần lượt là **1.208 (Train), 305 (Validation) và 300 (Test)**. Theo event_coverage.csv (`../data/processed/m2_6_final_binary_all_windows_w200_s100/event_coverage.csv`, tạo lại khi chạy pipeline), cả ba tập đạt **100% coverage**: mỗi event giao với ít nhất một window có **nhãn thật** FALL. Chỉ số này kiểm tra chính sách tạo nhãn/window, **không phải Event Recall của mô hình dự đoán**. Kết quả phát hiện event của các mô hình được trình bày riêng tại [tài liệu M3](03_ket_qua_m3.md).

## 5. Cấu trúc pipeline và cách nạp dữ liệu

### 5.1. Các thành phần chính trong source

File [src/final_binary_pipeline.py](../src/final_binary_pipeline.py) tổ chức phần nạp và kiểm tra dữ liệu thành ba thành phần:

| Thành phần | Trách nhiệm |
|---|---|
| `PipelineConfig` | Lưu đường dẫn artifact và cấu hình cố định của pipeline: seed, tần số 200 Hz, window/stride 200/100, sáu kênh và ngưỡng nhãn 0,10 |
| `SplitDataset` | Chứa các thành phần của một split sau khi nạp: `X`, `y`, `loss_mask`, `label_fraction` và `metadata` |
| `FinalBinaryPipeline` | Ghép dữ liệu M2 với nhãn M2.6; cung cấp `load_split()`, `verify_all()` và `recompute_event_coverage()` |

Mục đích của thiết kế này là để các script huấn luyện và đánh giá sử dụng **cùng một cách nạp dữ liệu**, tránh mỗi mô hình tự xử lý nhãn hoặc thứ tự window theo cách riêng.

Ví dụ nạp tập Train từ thư mục gốc của repository:

```python
from pathlib import Path
from src.final_binary_pipeline import PipelineConfig, FinalBinaryPipeline

config = PipelineConfig.from_project_root(Path("."))
pipeline = FinalBinaryPipeline(config)
train = pipeline.load_split("train")

print(train.X.shape, train.y.shape)  # (104401, 200, 6), (104401,)
```

### 5.2. Dữ liệu được đọc và kiểm tra như thế nào?

Khi gọi `load_split("train")`, pipeline lấy **tensor `X` và tỷ lệ nhãn** từ `m2_w200_s100/train.npz`, lấy **`y_binary` và loss mask** từ `final_binary_targets_train.npz`, sau đó ghép **metadata của từng window** từ `final_binary_window_metadata_train.csv.gz`.

Trước khi trả dữ liệu cho mô hình, loader kiểm tra kích thước mảng, kiểu dữ liệu, NaN/Inf, tổng tỷ lệ nhãn và sự nhất quán giữa `fall_fraction` với `y`. Hàm `verify_all()` kiểm tra thêm các vấn đề ở toàn bộ ba split như thứ tự window, ranh giới record, trùng subject giữa các tập, sáu nhóm window và event coverage. Các điều kiện quan trọng được kiểm tra tường minh nên vẫn hoạt động khi chạy Python với tùy chọn `-O`.

Coverage lưu trong CSV cũng được đối chiếu với kết quả tính lại từ **event manifest và window metadata**, thay vì chỉ tin vào bảng thống kê đã có. Trong bước đánh giá event M3, manifest tiếp tục được đối chiếu với annotation gốc.

Về đầu vào của AI, **chỉ `X` hoặc các đặc trưng trích từ `X`** được đưa vào mô hình; `y` là nhãn mục tiêu dùng khi huấn luyện/đánh giá. Các trường như subject, record, thời điểm, tỷ lệ nhãn, nhóm window và danh sách event chỉ phục vụ kiểm tra, thống kê và phân tích kết quả, **không được dùng làm feature**.

### 5.3. Các artifact cần thiết

| Artifact | Nội dung |
|---|---|
| `m2_w200_s100/{train,validation,test}.npz` | `X` dạng `float32`, shape `(N,200,6)` và `label_fraction` shape `(N,3)` |
| `m2_w200_s100/window_metadata_{split}.csv.gz` | Subject, record và vị trí của từng window |
| `m2_w200_s100/records_manifest.csv.gz`, `split_subjects.json`, `scaler.json`, `preprocessing_config.json` | Danh sách record, chia tập, tham số chuẩn hóa và cấu hình |
| `m2_6_final_binary_all_windows_w200_s100/final_binary_targets_{split}.npz` | `y_binary` dạng `int8` và `final_binary_training_loss_mask` dạng bool |
| `m2_6_final_binary_all_windows_w200_s100/final_binary_window_metadata_{split}.csv.gz` | Nhãn, tỷ lệ thời gian, sáu nhóm và thông tin biên sự kiện |
| `m2_6_final_binary_all_windows_w200_s100/fall_events.csv.gz`, `event_coverage.csv`, `final_binary_config.json` | Manifest sự kiện FALL, coverage và chính sách nhãn |

Pipeline M2 → M2.6 đã được chạy tái lập ở thư mục output riêng và đối chiếu với dữ liệu chính thức. Danh sách subject, scaler, tensor, fractions, nhãn, thứ tự window, metadata, nhóm window và event coverage đều khớp về giá trị. Những trường như đường dẫn output hoặc kích thước file nén có thể khác theo nơi lưu, nên không được xem là khác biệt dữ liệu.

## 6. Các file thực thi và cách kiểm tra pipeline

Các file Python chính liên quan đến M2/M2.6 gồm:

| File | Chức năng |
|---|---|
| [fall_detection_data.py](../src/fall_detection_data.py) | Đọc cảm biến/annotation, đổi đơn vị, chia subject, chuẩn hóa và tạo dữ liệu M2 |
| [prepare_data.py](../scripts/data/prepare_data.py) | Chạy quy trình từ raw/annotation sang M2 |
| [prepare_final_binary_labels.py](../scripts/data/prepare_final_binary_labels.py) | Tạo nhãn cuối cùng, metadata và sự kiện FALL cho M2.6 |
| [final_binary_pipeline.py](../src/final_binary_pipeline.py) | Nạp dữ liệu thống nhất và kiểm tra dữ liệu đầu vào của mô hình |
| [verify_final_pipeline.py](../scripts/data/verify_final_pipeline.py) | Kiểm tra tính nhất quán của dữ liệu M2/M2.6 |

Để kiểm tra các artifact hiện có mà **không tạo lại dữ liệu**, chạy từ thư mục gốc của repository:

```bash
.venv/bin/python -m scripts.data.verify_final_pipeline
.venv/bin/python -O -m scripts.data.verify_final_pipeline
```

Nếu cần tái lập toàn bộ dữ liệu, nên ghi kết quả vào thư mục mới để không đụng đến artifact chính thức:

```bash
.venv/bin/python -m scripts.data.prepare_data \
  --output-dir /tmp/fall-m2-rebuild \
  --reference-dir data/processed/m2_w200_s100

.venv/bin/python -m scripts.data.prepare_final_binary_labels \
  --source-dir /tmp/fall-m2-rebuild \
  --output-dir /tmp/fall-m26-rebuild

.venv/bin/python -m scripts.data.verify_final_pipeline \
  --m2-dir /tmp/fall-m2-rebuild \
  --authoritative-dir /tmp/fall-m26-rebuild
```

M2.6 hiện có thể được tạo trực tiếp từ M2 mà **không cần sidecar M2.5**. Trong `final_binary_config.json` vẫn còn trường `previous_a2_sidecar` để ghi nhận nguồn gốc lịch sử, nhưng đường dẫn đó không còn tồn tại và không được sử dụng khi chạy pipeline hiện tại. Vì vậy, không truyền `--previous-a2-dir` khi tái lập.

Từ kết quả kiểm tra và tái lập, M2/M2.6 cung cấp bộ dữ liệu đầu vào thống nhất cho bốn mô hình M3. Phần trích xuất đặc trưng và huấn luyện được trình bày trong [Đặc trưng và bốn mô hình M3](02_dac_trung_va_mo_hinh.md), còn kết quả đánh giá nằm trong [Kết quả M3](03_ket_qua_m3.md).