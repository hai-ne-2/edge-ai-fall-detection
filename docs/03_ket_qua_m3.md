# Kết quả thực nghiệm M3 và lựa chọn mô hình Random Forest

Tài liệu này tổng hợp kết quả huấn luyện và đánh giá bốn mô hình phát hiện té ngã gồm **Random Forest, Linear SVM, RBF SVM và CNN1D**. Các mô hình được so sánh trên cùng bộ dữ liệu SisFall đã xử lý ở M2.6. Ngoài chất lượng phân loại trên từng window, chúng ta còn đánh giá khả năng phát hiện sự kiện té ngã và thời gian suy luận của từng mô hình.

Kết quả được lấy từ các checkpoint đã lưu và ba file đánh giá chính thức: [phân tích threshold trên Validation](../artifacts/evaluation/validation_threshold_analysis.json), [đánh giá sự kiện trên Validation](../artifacts/evaluation/validation_event_analysis.json) và [kết quả Test cuối cùng](../artifacts/evaluation/final_test_evaluation.json). Các bảng dưới đây làm tròn metric để dễ theo dõi; những giá trị cần độ chính xác cao, đặc biệt là threshold, được lưu đầy đủ trong JSON. Mô hình và scaler không được huấn luyện lại trong các bước đánh giá này.

## 1. Thiết lập đánh giá

### 1.1. Dữ liệu sử dụng

Cả bốn mô hình đều sử dụng cách chia dữ liệu theo subject, với seed 42. Mỗi người tham gia chỉ xuất hiện trong một trong ba tập Train, Validation hoặc Test, qua đó hạn chế tình trạng tín hiệu của cùng một người xuất hiện đồng thời ở tập huấn luyện và tập đánh giá.

| Tập dữ liệu | Số subject | Tổng window | NOT FALL | FALL |
|---|---:|---:|---:|---:|
| Train | 26 | 104.401 | 101.495 | 2.906 |
| Validation | 6 | 24.600 | 23.873 | 727 |
| Test | 6 | 24.411 | 23.678 | 733 |

Tín hiệu được lấy mẫu ở **200 Hz**, chia thành các window dài **200 mẫu (1 giây)** với stride **100 mẫu (0,5 giây)**. Sáu kênh cảm biến được chuẩn hóa bằng các tham số chỉ tính trên Train. Random Forest và hai mô hình SVM sử dụng 34 đặc trưng được trích xuất từ mỗi window; riêng SVM có thêm bước chuẩn hóa 34 đặc trưng bằng scaler fit trên Train. CNN1D nhận trực tiếp tensor có kích thước `(N, 200, 6)`.

Nhãn nhị phân theo M2.6 được xác định bởi quy tắc `fall_fraction >= 0.10` là FALL, còn lại là NOT FALL. Toàn bộ window Train đều tham gia huấn luyện, bao gồm cả các trường hợp ALERT dễ gây nhầm lẫn. Chi tiết cách xử lý dữ liệu và cấu hình mô hình được trình bày trong [tài liệu dữ liệu](01_du_lieu_pipeline.md) và [tài liệu đặc trưng, mô hình](02_dac_trung_va_mo_hinh.md).

### 1.2. Các chỉ số đánh giá

Khi đánh giá ở mức window, chúng ta dùng confusion matrix với bốn giá trị: **TP** (dự đoán đúng FALL), **FN** (bỏ sót FALL), **FP** (báo FALL nhầm ở window NOT FALL) và **TN** (dự đoán đúng NOT FALL). Từ đó tính các chỉ số:

\[
\mathrm{Precision}=\frac{TP}{TP+FP},\qquad
\mathrm{Recall}=\frac{TP}{TP+FN}
\]

\[
\mathrm{F1}=\frac{2\,\mathrm{Precision}\,\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}},\qquad
\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}
\]

Bên cạnh đó, **Average Precision (AP)** được tính từ toàn bộ prediction score khi xét các ngưỡng phân loại khác nhau trên đường Precision–Recall. AP phản ánh khả năng xếp hạng mẫu FALL so với NOT FALL, chứ không phải Accuracy và cũng không phải Precision tại một threshold cố định. Vì lớp FALL chiếm tỷ lệ nhỏ, chỉ nhìn Accuracy sẽ không đủ để đánh giá khả năng phát hiện té ngã.

## 2. Kết quả Validation ở threshold mặc định

Đầu tiên, chúng ta đánh giá bốn mô hình trên Validation bằng threshold mặc định để có kết quả so sánh ban đầu. Random Forest và CNN1D sử dụng ngưỡng **0,5** trên score dự đoán; Linear SVM và RBF SVM sử dụng ngưỡng **0** đối với kết quả từ `decision_function()`. Score của hai mô hình SVM là điểm quyết định, **không phải xác suất**.

| Mô hình | TN | FP | FN | TP | Precision FALL | Recall FALL | F1 FALL | Accuracy | AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest (0,5) | 23.754 | 119 | 54 | 673 | 0,850 | 0,926 | 0,886 | 0,993 | 0,957 |
| Linear SVM (0) | 23.467 | 406 | 27 | 700 | 0,633 | 0,963 | 0,764 | 0,982 | 0,936 |
| RBF SVM (0) | 23.651 | 222 | 35 | 692 | 0,757 | 0,952 | 0,843 | 0,990 | 0,815 |
| CNN1D (0,5) | 23.376 | 497 | 17 | 710 | 0,588 | 0,977 | 0,734 | 0,979 | 0,949 |

Ở threshold mặc định, **Random Forest có F1 và AP cao nhất**, đồng thời chỉ tạo 119 FP. Tuy nhiên, Recall của RF là 92,6%, thấp hơn yêu cầu Recall tối thiểu 95% mà chúng ta đặt ra cho bước chọn ngưỡng sau đó. Trong khi đó, CNN1D đạt Recall 97,7%, nhưng có tới 497 FP, khiến Precision thấp hơn đáng kể.

Kết quả này cho thấy mỗi mô hình có cách đánh đổi khác nhau giữa việc phát hiện nhiều trường hợp FALL và hạn chế cảnh báo nhầm. Vì vậy, chúng ta không sử dụng nguyên threshold mặc định để kết luận cuối cùng mà tiếp tục lựa chọn threshold trên Validation theo một tiêu chí chung.

## 3. Lựa chọn threshold trên Validation

Mục tiêu của bước này là **đảm bảo Recall của lớp FALL đạt ít nhất 95%**, sau đó giảm số cảnh báo nhầm nhiều nhất có thể. Cụ thể, trong các threshold đạt `Recall FALL >= 0.95`, chúng ta chọn threshold có **số FP thấp nhất**. Nếu nhiều threshold cùng số FP, ưu tiên ít FN hơn, rồi chọn threshold cao hơn.

Quy tắc được áp dụng riêng cho từng mô hình và chỉ sử dụng **Validation**. Sau khi xác định xong, threshold được giữ nguyên khi đánh giá Test. Kết quả và giá trị ngưỡng đầy đủ được lưu trong [validation_threshold_analysis.json](../artifacts/evaluation/validation_threshold_analysis.json).

| Mô hình | Threshold đã chọn | TN | FP | FN | TP | Precision | Recall | F1 | Accuracy | AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0,3224545942621212 | 23.630 | 243 | 36 | 691 | 0,740 | 0,950 | 0,832 | 0,989 | 0,957 |
| Linear SVM | 0,1578424476304794 | 23.568 | 305 | 35 | 692 | 0,694 | 0,952 | 0,803 | 0,986 | 0,936 |
| RBF SVM | 0,03362828261875761 | 23.656 | 217 | 36 | 691 | 0,761 | 0,950 | 0,845 | 0,990 | 0,815 |
| CNN1D | 0,7843636870384216 | 23.613 | 260 | 36 | 691 | 0,727 | 0,950 | 0,824 | 0,988 | 0,949 |

So với ngưỡng mặc định, RF cần **giảm threshold từ 0,5 xuống khoảng 0,3225**. Nhờ vậy, số FN giảm từ 54 còn 36, đổi lại FP tăng từ 119 lên 243. Với Linear SVM, RBF SVM và CNN1D, threshold được nâng lên để giảm cảnh báo nhầm trong khi vẫn đáp ứng ràng buộc Recall: Linear SVM giảm 101 FP và tăng 8 FN; RBF SVM giảm 5 FP và tăng 1 FN; CNN1D giảm 237 FP và tăng 19 FN.

Sau khi áp dụng quy tắc này, cả bốn mô hình đều đạt Recall trên 95% hoặc xấp xỉ mức yêu cầu theo số làm tròn trong bảng. RBF SVM có F1 cao nhất trên Validation tại các threshold đã chọn (**0,845**), còn RF có AP cao nhất (**0,957**).

**AP vẫn được giữ trong bảng threshold đã khóa** vì chỉ số này được tính từ toàn bộ score trước khi chuyển thành nhãn 0/1. Thay đổi threshold làm Precision, Recall, F1, Accuracy và confusion matrix thay đổi, nhưng không làm AP thay đổi nếu score và dữ liệu giữ nguyên. Cần lưu ý rằng threshold được chọn trên Validation có thể cho kết quả thuận lợi hơn trên chính tập này so với khi áp dụng cho dữ liệu chưa gặp.

## 4. Đánh giá phát hiện sự kiện trên Validation

Việc đánh giá theo từng window chưa phản ánh đầy đủ cách một hệ thống phát hiện té ngã hoạt động. Một lần té ngã có thể kéo dài qua nhiều window liên tiếp, trong khi nhiều window báo FALL có thể chỉ tạo thành một đợt cảnh báo. Do đó, ngoài các metric phân loại, chúng ta đánh giá thêm ở **mức sự kiện (event-level)**.

Một sự kiện FALL thật là một đoạn liên tục được gán FALL trong temporal annotation của cùng record, có khoảng thời gian `[start_sample, end_sample)` (bao gồm điểm đầu, không bao gồm điểm cuối). Các window được mô hình dự đoán FALL trong cùng record sẽ được ghép thành một **alarm episode** nếu khoảng thời gian của chúng giao nhau với độ dài dương. Không ghép các window ở những record khác nhau và chưa áp dụng cơ chế làm mượt hay chống báo lặp.

Theo quy tắc đánh giá hiện tại, một sự kiện được xem là phát hiện thành công nếu **ít nhất một window dự đoán FALL giao với sự kiện đó**, kể cả khi chỉ giao một mẫu. Ngược lại, alarm episode không giao với sự kiện FALL nào được tính là false alarm episode. Một event có thể giao nhiều episode và một episode có thể giao nhiều event; khi tính Event Recall, mỗi event thật chỉ được đếm một lần.

| Mô hình | Event phát hiện/tổng | Event bỏ sót | Event Recall | Tổng alarm episodes | True episodes | False episodes |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 305/305 | 0 | 100% | 382 | 305 | 77 |
| Linear SVM | 304/305 | 1 | 99,67% | 416 | 304 | 112 |
| RBF SVM | 304/305 | 1 | 99,67% | 341 | 304 | 37 |
| CNN1D | 304/305 | 1 | 99,67% | 373 | 305 | 68 |

Trên Validation có **305 sự kiện FALL thật**. Random Forest phát hiện được cả 305 sự kiện, trong khi ba mô hình còn lại đều bỏ sót một sự kiện thuộc các record `SA22/D11` khác nhau. Đáng chú ý, RBF SVM có ít false alarm episodes nhất (**37**), dù Event Recall thấp hơn RF một sự kiện.

Số **FP tính theo window** không tương đương với số **false alarm episodes**: nhiều window có thể nằm trong cùng một episode, hoặc một window bị tính FP theo nhãn window vẫn thuộc episode giao với một sự kiện FALL thật. Vì thế, các chỉ số ở hai mức đánh giá cần được xem cùng nhau. Chẳng hạn, CNN1D có 305 true episodes nhưng chỉ phát hiện 304 event, vì một event có thể tạo ra nhiều episode.

Ngoài ra, **event coverage 100% của M2.6** chỉ xác nhận rằng mỗi sự kiện thật giao với ít nhất một window có *nhãn thật* FALL. Đây là kiểm tra về dữ liệu và chính sách gán nhãn, không phải kết quả phát hiện của mô hình.

## 5. Kết quả trên tập Test cuối cùng

Sau khi huấn luyện mô hình và khóa threshold bằng Train/Validation, chúng ta sử dụng **Test để đánh giá cuối cùng**. Trong bước này, không điều chỉnh lại checkpoint, tham số huấn luyện hay threshold dựa trên kết quả Test.

### 5.1. Kết quả phân loại theo window

| Mô hình | TN | FP | FN | TP | Precision | Recall | F1 | Accuracy | AP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 23.464 | 214 | 32 | 701 | 0,766 | 0,956 | **0,851** | 0,990 | **0,962** |
| Linear SVM | 23.381 | 297 | 32 | 701 | 0,702 | 0,956 | 0,810 | 0,987 | 0,939 |
| RBF SVM | 23.391 | 287 | 23 | 710 | 0,712 | **0,969** | 0,821 | 0,987 | 0,825 |
| CNN1D | 23.412 | 266 | 35 | 698 | 0,724 | 0,952 | 0,823 | 0,988 | 0,942 |

Trên **733 window FALL của Test**, RBF SVM phát hiện đúng 710 window, đạt Recall cao nhất (**96,9%**). Random Forest phát hiện đúng 701 window, tương ứng Recall **95,6%**, nhưng có Precision (**76,6%**) và F1 (**85,1%**) cao hơn các mô hình còn lại. AP của RF cũng cao nhất, đạt **96,2%** theo số làm tròn trong bảng.

Kết quả cho thấy không có mô hình nào tốt nhất ở tất cả tiêu chí. RBF SVM ưu tiên phát hiện nhiều window FALL hơn; RF cân bằng tốt hơn giữa phát hiện FALL và hạn chế FP trên tập Test này.

### 5.2. Kết quả ở mức sự kiện

| Mô hình | Event phát hiện/tổng | Event bỏ sót | Event Recall | Tổng alarm episodes | True episodes | False episodes |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 300/300 | 0 | 100% | 352 | 300 | 52 |
| Linear SVM | 300/300 | 0 | 100% | 405 | 301 | 104 |
| RBF SVM | 300/300 | 0 | 100% | 349 | 300 | **49** |
| CNN1D | 300/300 | 0 | 100% | 370 | 301 | 69 |

Theo quy tắc overlap đang sử dụng, cả bốn mô hình đều phát hiện được **300/300 sự kiện FALL** trong Test. Tuy vậy, số false alarm episodes có sự khác biệt: RBF SVM ít nhất với **49 đợt**, tiếp theo là RF với **52 đợt**, CNN1D với 69 và Linear SVM với 104.

Cần nhấn mạnh rằng Event Recall 100% ở đây **không có nghĩa hệ thống chắc chắn phát hiện được mọi cú té ngã trong thực tế**. Một window dự đoán FALL chỉ cần giao một mẫu với đoạn FALL thật đã được tính là phát hiện; cách đánh giá này chưa xét thời gian trễ hoặc độ dài thực sự của phần tín hiệu được phát hiện đúng.

### 5.3. So sánh Validation và Test

Để xem kết quả thay đổi như thế nào khi chuyển sang nhóm subject chưa dùng để chọn threshold, bảng sau so sánh Test với Validation **ở cùng threshold đã khóa**. Các chênh lệch được tính theo **điểm phần trăm**.

| Mô hình | Δ Precision | Δ Recall | Δ F1 | Δ AP |
|---|---:|---:|---:|---:|
| Random Forest | +2,63 | +0,59 | +1,87 | +0,55 |
| Linear SVM | +0,83 | +0,45 | +0,72 | +0,28 |
| RBF SVM | −4,89 | +1,81 | −2,45 | +0,96 |
| CNN1D | −0,25 | +0,18 | −0,10 | −0,68 |

RF có F1 Test cao hơn Validation khoảng **1,87 điểm phần trăm**, trong khi F1 của RBF SVM giảm **2,45 điểm phần trăm**. Những khác biệt này phản ánh kết quả trên hai nhóm subject riêng biệt; không thể xem chúng là bằng chứng mô hình tự cải thiện sau huấn luyện. Tương tự, số alarm episodes ở hai tập không nên so trực tiếp như một tỷ lệ cải thiện vì số record và số subject khác nhau.

### 5.4. Lựa chọn Random Forest

Từ kết quả tổng hợp, **Random Forest được chọn làm mô hình chính** cho giai đoạn tiếp theo. Trên Test, RF đạt **F1 = 0,851**, **AP = 0,962**, **Precision = 0,766**, cao nhất trong bốn mô hình ở các chỉ số này. RF cũng đạt Recall trên mức 95% đã đặt ra và có số false alarm episodes tương đối thấp (**52**). Tuy nhiên, cần ghi nhận RBF SVM có **Recall cao hơn** và **ít hơn RF ba false alarm episodes** trên cùng Test.

**Giới hạn về thời điểm lựa chọn:** các tài liệu và checkpoint hiện có **không chứng minh Random Forest đã được lựa chọn trước khi xem kết quả Test**. Vì vậy, việc chọn RF sau khi tổng hợp kết quả có nguy cơ thiên lệch lựa chọn mô hình theo Test. Dù Test không được dùng để điều chỉnh checkpoint, hyperparameter hay threshold, hiệu năng của mô hình được chọn vẫn cần kiểm tra trên dữ liệu độc lập mới trước khi đưa ra kết luận chắc chắn về khả năng triển khai.

## 6. So sánh tốc độ suy luận và tài nguyên

Ngoài chất lượng dự đoán, chúng ta còn đo **inference latency** để xem bốn mô hình cần bao nhiêu thời gian xử lý một window. Kết quả được lưu trong [benchmark bốn mô hình M3.14](../artifacts/evaluation/inference_benchmark.json) và [thử nghiệm riêng của RF với `n_jobs`](../artifacts/evaluation/rf_njobs_benchmark.json).

### 6.1. Môi trường và cách đo

Các phép đo được thực hiện trên **Intel Core i5-1135G7 (4 nhân/8 luồng), RAM 15,36 GiB**, hệ điều hành Linux, Python 3.12.3, NumPy 2.5.4, scikit-learn 1.9.1 và PyTorch 2.15.0+cpu. CNN1D chạy **trên CPU**, không sử dụng CUDA. OpenBLAS dùng 8 luồng và PyTorch dùng 4 luồng tính toán; phép đo không chủ động thay đổi giới hạn thread của process.

Từ 24.600 window Validation, chúng ta chọn **240 window** bằng seed 42, gồm **120 FALL và 120 NOT FALL**, trải trên **6 subject và 224 record**. Trong đó, chỉ bốn subject có window FALL. Cách chọn cân bằng lớp nhằm kiểm tra tốc độ trên cả hai loại đầu vào, không đại diện cho tỷ lệ té ngã trong thực tế. Nhãn chỉ được dùng để chọn mẫu và kiểm tra tính đúng đắn, không đưa vào mô hình khi suy luận.

Mỗi lần dự đoán chỉ xử lý **một window (batch size = 1)**. Benchmark M3.14 ban đầu chạy **5 lượt cho mỗi mô hình** trên cùng 240 window; thí nghiệm đối chứng `n_jobs` của RF dùng lại đúng các window đó và chạy **6 lượt cho mỗi cấu hình**. Các mô hình được nạp trước, có warm-up và sử dụng `time.perf_counter_ns()` để đo thời gian.

Thời gian suy luận được tách thành ba phần:

- **Preprocessing:** trích 34 đặc trưng cho RF/SVM; hai SVM còn áp dụng scaler 34 đặc trưng. Với CNN1D, phần này gồm chuyển window NumPy thành tensor.
- **Model-only:** chạy `predict_proba()` của RF, `decision_function()` của SVM, hoặc forward và sigmoid của CNN1D. Thao tác đổi chiều tensor nằm trong `forward()` của CNN được tính vào model-only.
- **End-to-end inference:** tính từ lúc window `(200,6)` **đã chuẩn hóa và có sẵn trong RAM** đến khi thu được score và nhãn sau threshold đã khóa. Đây là tổng thời gian dùng để so sánh các mô hình.

Thời gian đo **không bao gồm** đọc file, load checkpoint, thu thập dữ liệu cảm biến, truyền dữ liệu hay phát cảnh báo. Vì vậy, kết quả không phải độ trễ từ lúc người dùng bắt đầu té ngã đến khi hệ thống cảnh báo.

### 6.2. Kết quả latency của bốn mô hình

| Mô hình | Pre mean (ms) | Model mean (ms) | Tổng mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Window/s¹ | Checkpoint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 0,249 | 7,565 | 7,815 | 7,778 | 8,310 | 8,831 | 127,9 | 2,60 MiB |
| Linear SVM | 0,271 | 0,077 | 0,348 | 0,339 | 0,428 | 0,604 | 2.856,2 | 2,32 KiB |
| RBF SVM | 0,291 | 0,318 | 0,609 | 0,590 | 0,718 | 0,917 | 1.635,7 | 0,655 MiB |
| CNN1D | 0,005 | 0,259 | 0,264 | 0,262 | 0,318 | 0,351 | 3.732,5 | 0,875 MiB |

¹ *Window/s* được tính bằng số window đã xử lý chia cho tổng thời gian chạy thực đo, **có tính overhead của vòng lặp**, không suy ra từ `1000/P50`. RF dùng 1.440 lượt của phép đối chứng `n_jobs`; ba mô hình còn lại dùng 1.200 lượt từ benchmark M3.14. Vì hai nguồn đo khác nhau, bảng được dùng để so sánh tham khảo trong cùng môi trường máy, không phải một phép đo đồng thời duy nhất.

Trong các cấu hình được trình bày ở bảng, **CNN1D có tổng latency thấp nhất**, trung bình **0,264 ms/window**, tiếp theo là Linear SVM (**0,348 ms**) và RBF SVM (**0,609 ms**). Random Forest cần **7,815 ms/window** khi dùng `n_jobs=1`. Như vậy, RF có chất lượng phân loại tốt hơn trên Test nhưng chậm hơn đáng kể so với các mô hình còn lại trong phép đo batch size 1 trên laptop.

### 6.3. Thử nghiệm `n_jobs` của Random Forest

Checkpoint RF chính thức được huấn luyện với **150 cây quyết định** và lưu `n_jobs=2`. Trong benchmark M3.14 ban đầu, cấu hình này có tổng latency trung bình **22,005 ms/window**. Vì dự đoán từng window là một tác vụ tương đối nhỏ, chúng ta thực hiện thêm phép đối chứng để kiểm tra ảnh hưởng của số worker song song.

Ở phép đo riêng trên cùng 240 window Validation, `n_jobs=1` có tổng latency trung bình **7,815 ms**, còn `n_jobs=2` là **22,055 ms**. Như vậy, `n_jobs=1` nhanh hơn **2,82 lần** trong phép đối chứng này. Phần chênh lệch chủ yếu nằm ở `predict_proba()`, trong khi thời gian trích đặc trưng thay đổi ít. Kết quả phù hợp với khả năng phát sinh chi phí điều phối xử lý song song khi chỉ có một mẫu, nhưng phép đo chưa tách riêng mọi nguyên nhân gây chậm.

Hai cấu hình sử dụng **cùng checkpoint, 150 cây và threshold Validation**. Sai khác score tối đa chỉ **2,22 × 10⁻¹⁶** và nhãn dự đoán khớp **240/240 window**. Chúng ta chỉ thay đổi thuộc tính `n_jobs` trong RAM để đo, **không chỉnh sửa checkpoint chính thức**, nên đây là thay đổi cách thực thi suy luận chứ không phải huấn luyện hay tạo thêm mô hình mới.

### 6.4. Mức sử dụng tài nguyên và nhận xét

Trong phiên benchmark M3.14 gốc, khi cả bốn mô hình đã được nạp và RF còn sử dụng `n_jobs=2`, process đạt khoảng **522 MiB RAM** theo peak RSS được lấy mẫu mỗi 50 ms. Tổng CPU time là **21,05 giây** trong **27,89 giây** wall time, tương đương trung bình khoảng **0,755 nhân logic**.

Đây là số đo **cho toàn bộ phiên benchmark**, bao gồm Python, dữ liệu Validation và các mô hình đã nạp. Không thể từ đó suy ra RAM hoặc CPU riêng của từng mô hình; phép lấy mẫu cũng có thể bỏ qua những đỉnh sử dụng bộ nhớ diễn ra rất ngắn. Các file JSON benchmark còn lưu min, max, độ lệch chuẩn và những thống kê chi tiết khác của từng pha đo.

Với stride 100 mẫu ở 200 Hz, cứ khoảng **0,5 giây** sẽ có một window mới nếu dữ liệu được thu liên tục. Latency trung bình của RF trên laptop thấp hơn khoảng thời gian này, cho thấy mô hình có khả năng đáp ứng nhịp xử lý window **trong điều kiện benchmark hiện tại**. Tuy nhiên, kết quả đó chưa đủ để khẳng định khả năng chạy trên ESP32, với MPU6050 hoặc trong hệ thống cảm biến thực tế có truyền dữ liệu và cảnh báo.

## 7. Giới hạn của kết quả và hướng triển khai tiếp theo

M3 đã hoàn thành việc huấn luyện, so sánh mô hình, lựa chọn threshold và đánh giá trên SisFall. Tuy nhiên, để sử dụng kết quả này một cách phù hợp, cần làm rõ những giới hạn sau:

- **Dữ liệu có kiểm soát:** SisFall chủ yếu gồm các hoạt động và tình huống té ngã được thực hiện trong điều kiện thu thập dữ liệu, nên kết quả chưa đại diện đầy đủ cho các cú té ngã ngoài đời thực, đặc biệt ở người lớn tuổi.
- **Quy tắc đánh giá event còn rộng:** chỉ cần một predicted-positive window giao với sự kiện FALL ít nhất một mẫu đã được tính là phát hiện. Event Recall 100% trên Test vì vậy không đồng nghĩa khả năng cảnh báo hoàn hảo hoặc kịp thời.
- **Nhãn ở biên sự kiện:** các window có `0 < fall_fraction < 0.10` vẫn được gán NOT FALL theo chính sách M2.6, dù có giao với đoạn FALL thật. Điều này có thể gây sai khác khi dự đoán gần thời điểm bắt đầu hoặc kết thúc té ngã.
- **Các hoạt động dễ gây nhầm lẫn:** ALERT hard negatives vẫn có thể bị dự đoán thành FALL. Những event trong các record ADL `SA22/D11` từng bị Linear SVM, RBF SVM và CNN1D bỏ sót trên Validation; Test không có cùng trường hợp này nên không thể kết luận khó khăn đó đã được giải quyết.
- **Giới hạn về đánh giá và lựa chọn mô hình:** Test đã được giữ độc lập khi điều chỉnh checkpoint và threshold, nhưng quyết định cuối cùng chọn RF được đưa ra sau khi tổng hợp kết quả. Do đó, cần kiểm tra trên dữ liệu độc lập mới để đánh giá khách quan hơn.
- **Chưa đo đầy đủ chi phí huấn luyện và triển khai:** checkpoint RF/SVM không lưu thời gian fit và peak RAM. Checkpoint CNN1D có thời gian theo epoch nhưng không có phép đo RAM đầy đủ cho cả bốn mô hình. Benchmark hiện tại mới đo suy luận từ window đã chuẩn hóa trong RAM, chưa đo detection latency, tốc độ truyền dữ liệu hoặc mức tiêu thụ tài nguyên của hệ thống thực tế.
- **Khác biệt giữa cảm biến:** mô hình được huấn luyện trên dữ liệu ADXL345 và ITG3200 trong SisFall; chưa có đánh giá độc lập với tín hiệu MPU6050 hoặc phần cứng dự kiến sử dụng ở giai đoạn tiếp theo.

Nhìn chung, **Random Forest là mô hình chính được lựa chọn từ các kết quả thực nghiệm hiện có**, với F1 và AP Test cao nhất trong bốn mô hình và Recall đáp ứng yêu cầu đặt ra. Dù vậy, RBF SVM vẫn có lợi thế về Recall và số false alarm episodes, còn CNN1D có tốc độ suy luận nhanh nhất trên CPU laptop trong phép benchmark. Những đánh đổi này cần được giữ lại khi thiết kế hệ thống phát hiện té ngã ở giai đoạn tiếp theo, thay vì chỉ dựa vào một metric duy nhất.