# Trích xuất đặc trưng và xây dựng bốn mô hình M3

Tài liệu này trình bày cách dữ liệu sau bước tiền xử lý M2.6 được đưa vào các mô hình phát hiện té ngã, từ việc trích xuất đặc trưng đến huấn luyện, lưu mô hình và tạo dự đoán. Đồ án sử dụng bốn mô hình để so sánh: **Random Forest, Linear SVM, RBF SVM và CNN1D**.

Cả bốn mô hình đều sử dụng cùng cách chia dữ liệu theo subject và cùng bộ nhãn nhị phân **NOT FALL (0) / FALL (1)**. Dữ liệu Train được dùng để huấn luyện, Validation để đánh giá và lựa chọn ngưỡng dự đoán, còn Test dành cho lần đánh giá cuối cùng. Quy trình chuẩn bị dữ liệu được trình bày trong [tài liệu dữ liệu và pipeline](01_du_lieu_pipeline.md).

## 1. Dữ liệu đầu vào của các mô hình

Sau khi nạp qua `FinalBinaryPipeline.load_split()`, dữ liệu cảm biến có dạng **`(N, 200, 6)`**, trong đó:

- `N` là số window trong tập dữ liệu.
- `200` là số mẫu của một window, tương ứng một giây ở tần số 200 Hz.
- `6` là các kênh `ax, ay, az, wx, wy, wz`.

Các giá trị cảm biến đã được chuẩn hóa bằng mean và độ lệch chuẩn tính trên Train ở bước M2. Tuy nhiên, bốn mô hình không sử dụng dữ liệu này theo cùng một cách.

| Mô hình | Dữ liệu đưa vào | Cách xử lý |
|---|---|---|
| Random Forest | `(N, 34)` | Trích xuất 34 đặc trưng từ từng window |
| Linear SVM | `(N, 34)` | Trích xuất 34 đặc trưng, sau đó chuẩn hóa các đặc trưng |
| RBF SVM | `(N, 34)` | Sử dụng cùng 34 đặc trưng và bộ chuẩn hóa với Linear SVM |
| CNN1D | `(N, 200, 6)` | Sử dụng trực tiếp chuỗi tín hiệu đã chuẩn hóa; đổi thành `(N, 6, 200)` khi đưa vào mạng |

Với Random Forest và SVM, mỗi window được biểu diễn bằng một vector gồm 34 giá trị tóm tắt đặc điểm chuyển động. Trong khi đó, CNN1D nhận toàn bộ 200 mẫu theo thứ tự thời gian để tự học các đặc trưng từ chuỗi tín hiệu.

Các thông tin như subject ID, tên record, vị trí window, tỷ lệ nhãn BKG/ALERT/FALL hoặc nhóm window **không được sử dụng làm đầu vào dự đoán**. Chúng chỉ phục vụ quản lý dữ liệu, kiểm tra và phân tích kết quả. Nhãn nhị phân `y` được dùng làm mục tiêu huấn luyện, không phải đặc trưng đầu vào.

## 2. Trích xuất 34 đặc trưng

Đồ án xây dựng bộ 34 đặc trưng bằng hàm [`extract_features()`](../src/feature_engineering.py). Mục đích là chuyển chuỗi tín hiệu dài 200 mẫu thành một vector ngắn hơn nhưng vẫn giữ được các thông tin về mức độ chuyển động, sự dao động và tốc độ thay đổi tín hiệu.

Gọi $z_{t,c}$ là giá trị cảm biến **đã chuẩn hóa tại M2** ở thời điểm $t$, thuộc kênh $c$. Mỗi window có $T=200$ mẫu. Khoảng thời gian giữa hai mẫu liên tiếp là:

$$
\Delta t=\frac{1}{200}=0{,}005\ \text{giây}.
$$

Tổng cộng 34 đặc trưng được chia thành ba nhóm.

### 2.1. Nhóm thống kê theo từng kênh — 24 đặc trưng

Với mỗi trong sáu kênh cảm biến, pipeline tính bốn giá trị:

- **Mean:** giá trị trung bình của tín hiệu trong window.
- **Standard deviation:** mức độ dao động quanh giá trị trung bình.
- **Minimum:** giá trị nhỏ nhất.
- **Maximum:** giá trị lớn nhất.

Các công thức được sử dụng là:

$$
\mu_c=\frac{1}{T}\sum_{t=1}^{T}z_{t,c},
$$

$$
\sigma_c=\sqrt{\frac{1}{T}\sum_{t=1}^{T}(z_{t,c}-\mu_c)^2},
$$

$$
\min_c=\min_{1\le t\le T}z_{t,c},\qquad
\max_c=\max_{1\le t\le T}z_{t,c}.
$$

Độ lệch chuẩn được tính với mẫu số $T$, tương ứng `ddof=0` trong NumPy. Vì có sáu kênh và mỗi kênh tạo ra bốn đặc trưng, nhóm này gồm **6 × 4 = 24 đặc trưng**. Thứ tự được giữ cố định: `mean, std, min, max` của `ax`, tiếp đến `ay`, `az`, `wx`, `wy` và `wz`.

Ví dụ minh họa, nếu một kênh có ba giá trị chuẩn hóa là `0, 1, 2` thì:

$$
\mu=\frac{0+1+2}{3}=1,
$$

$$
\sigma=\sqrt{\frac{(0-1)^2+(1-1)^2+(2-1)^2}{3}}
=\sqrt{\frac{2}{3}}\approx0{,}816.
$$

Giá trị nhỏ nhất là `0`, lớn nhất là `2`. Ví dụ chỉ dùng ba mẫu để dễ theo dõi phép tính; trong dữ liệu thật, mỗi window có 200 mẫu.

### 2.2. Nhóm độ lớn vector — 6 đặc trưng

Ngoài việc xem xét từng trục riêng lẻ, pipeline còn tính độ lớn của vector gia tốc và vector vận tốc góc tại mỗi thời điểm.

Đặt:

$$
\mathbf a_t=(z_{t,ax},z_{t,ay},z_{t,az}),\qquad
\mathbf w_t=(z_{t,wx},z_{t,wy},z_{t,wz}).
$$

Độ lớn của hai vector được tính theo công thức:

$$
m_t^a=\lVert\mathbf a_t\rVert_2
=\sqrt{z_{t,ax}^2+z_{t,ay}^2+z_{t,az}^2},
$$

$$
m_t^w=\lVert\mathbf w_t\rVert_2
=\sqrt{z_{t,wx}^2+z_{t,wy}^2+z_{t,wz}^2}.
$$

Sau khi tính độ lớn cho 200 thời điểm, pipeline lấy **mean, standard deviation (`ddof=0`) và maximum** của mỗi chuỗi. Như vậy, hai loại vector tạo ra **2 × 3 = 6 đặc trưng**.

Chẳng hạn, nếu vector gia tốc đã chuẩn hóa tại một thời điểm là `(0,3; 0,4; 0)` thì độ lớn của nó bằng:

$$
\sqrt{0{,}3^2+0{,}4^2+0^2}=0{,}5.
$$

Nhóm đặc trưng này giúp biểu diễn mức độ chuyển động tổng hợp trên ba trục, thay vì chỉ dựa vào từng trục riêng lẻ.

### 2.3. Nhóm tốc độ thay đổi tín hiệu — 4 đặc trưng

Để mô tả những thay đổi nhanh giữa hai mẫu liên tiếp, pipeline tính độ chênh lệch vector rồi chia cho khoảng thời gian lấy mẫu:

$$
r_t^a=\frac{\lVert\mathbf a_t-\mathbf a_{t-1}\rVert_2}{\Delta t},\qquad
r_t^w=\frac{\lVert\mathbf w_t-\mathbf w_{t-1}\rVert_2}{\Delta t},
\quad t=2,\ldots,T.
$$

Một window có 200 mẫu nên mỗi chuỗi tốc độ thay đổi có **199 giá trị**. Pipeline lấy **mean** và **maximum** của hai chuỗi, tạo ra **2 × 2 = 4 đặc trưng**.

Ví dụ, nếu vector gia tốc ở hai mẫu liên tiếp lần lượt là `(0,3; 0,4; 0)` và `(0; 0; 0)`, độ lớn chênh lệch là `0,5`. Khi đó:

$$
r^a=\frac{0{,}5}{0{,}005}=100.
$$

Đây là giá trị tốc độ thay đổi **trên thang tín hiệu đã chuẩn hóa**, không phải gia tốc thay đổi 100 g/s trong thực tế.

### 2.4. Tổng hợp các đặc trưng

| Nhóm | Cách tính | Số đặc trưng |
|---|---|---:|
| Thống kê từng kênh | Mean, std, min, max trên 6 kênh | 24 |
| Độ lớn vector | Mean, std, max của vector gia tốc và vận tốc góc | 6 |
| Tốc độ thay đổi | Mean, max của độ chênh lệch vector theo thời gian | 4 |
| **Tổng** | | **34** |

Cần lưu ý rằng các công thức được áp dụng trên **giá trị z-score của từng kênh**, không phải số đo vật lý ban đầu. Vì mỗi kênh được chuẩn hóa bằng mean/std riêng, độ lớn vector và tốc độ thay đổi ở đây không còn mang đơn vị g, °/s, g/s hoặc °/s². Chúng được dùng như các đặc trưng số học để mô hình học sự khác biệt giữa các kiểu chuyển động.

Hàm [`extract_features()`](../src/feature_engineering.py) trả về dữ liệu `float32` và giữ nguyên thứ tự window. Thứ tự 34 đặc trưng được quản lý bằng `FEATURE_NAMES`, đồng thời được kiểm tra trong quá trình nạp mô hình và scaler. Ví dụ:

```python
from src.final_binary_pipeline import PipelineConfig, FinalBinaryPipeline
from src.feature_engineering import extract_features
from pathlib import Path

config = PipelineConfig.from_project_root(Path("."))
pipeline = FinalBinaryPipeline(config)
train = pipeline.load_split("train")

X34 = extract_features(train.X)  # (104401, 34)
y = train.y                     # (104401,)
```

## 3. Chuẩn hóa dữ liệu trước khi huấn luyện

Pipeline sử dụng **hai bước chuẩn hóa khác nhau**. Hai bước này có mục đích riêng và không được thay thế cho nhau.

### 3.1. Chuẩn hóa sáu kênh cảm biến ở M2

Trước khi cắt window, các tín hiệu thuộc Train được đổi về g và °/s, sau đó tính mean và độ lệch chuẩn cho từng kênh. Giá trị mới được tạo theo công thức:

$$
z_{t,c}=\frac{x_{t,c}-\mu_c^{\mathrm{Train}}}{\sigma_c^{\mathrm{Train}}}.
$$

Trong đó, $x_{t,c}$ là giá trị cảm biến sau khi đổi đơn vị; $\mu_c^{\mathrm{Train}}$ và $\sigma_c^{\mathrm{Train}}$ là thống kê của kênh $c$ tính **chỉ từ Train**. Validation và Test sử dụng lại đúng các tham số này, không tự fit scaler riêng.

Kết quả của bước này là `X` dạng `(N, 200, 6)`. Đây là dữ liệu đầu vào chung để trích đặc trưng cho Random Forest/SVM hoặc đưa thẳng vào CNN1D.

### 3.2. Chuẩn hóa 34 đặc trưng cho SVM

Sau khi trích xuất 34 đặc trưng, hai mô hình SVM còn sử dụng thêm một `StandardScaler`. Scaler này được fit trên **104.401 vector Train** bằng [`prepare_svm_scaler.py`](../scripts/training/prepare_svm_scaler.py) và lưu tại [`artifacts/svm/feature_scaler.joblib`](../artifacts/svm/feature_scaler.joblib).

Đối với Validation và Test, pipeline chỉ gọi `transform()` với scaler đã lưu. Bước này giúp các đặc trưng có thang giá trị phù hợp hơn khi SVM tính ranh giới phân loại và khoảng cách trong không gian đặc trưng.

Random Forest **không sử dụng scaler 34 đặc trưng thứ hai**; mô hình nhận trực tiếp các đặc trưng trích từ tín hiệu đã chuẩn hóa ở M2. CNN1D không dùng vector 34 đặc trưng, mà nhận chuỗi tín hiệu `(N, 200, 6)` sau bước chuẩn hóa đầu tiên.

## 4. Các mô hình được huấn luyện

Đồ án triển khai bốn mô hình trên cùng dữ liệu và chính sách nhãn M2.6 để so sánh hai hướng tiếp cận: **Machine Learning sử dụng đặc trưng thiết kế sẵn** và **Deep Learning học đặc trưng trực tiếp từ chuỗi tín hiệu**.

### 4.1. Random Forest

Random Forest sử dụng 34 đặc trưng của mỗi window và kết hợp dự đoán từ nhiều cây quyết định. Cấu hình đã huấn luyện gồm **150 cây**, `max_depth=16`, `min_samples_leaf=3`, `class_weight="balanced"`, `random_state=42` và `n_jobs=2`.

Mô hình được lưu tại [`artifacts/random_forest/rf_baseline.joblib`](../artifacts/random_forest/rf_baseline.joblib). Khi suy luận, `predict_proba()` tạo score cho lớp FALL. Checkpoint gốc giữ `n_jobs=2`; thực nghiệm bổ sung ở [tài liệu kết quả M3](03_ket_qua_m3.md) cho thấy có thể thay `n_jobs=1` **chỉ trong RAM khi dự đoán từng window** để giảm latency trên máy đã đo, mà không huấn luyện lại hoặc thay đổi các cây.

### 4.2. Linear SVM

Linear SVM tìm ranh giới phân loại tuyến tính trong không gian 34 đặc trưng đã được chuẩn hóa ở bước thứ hai. Cấu hình gồm `C=1`, `class_weight="balanced"`, `dual=False`, `max_iter=10000` và `random_state=42`.

Mô hình được lưu tại [`artifacts/svm/linear_svm_baseline.joblib`](../artifacts/svm/linear_svm_baseline.joblib). Kết quả từ `decision_function()` là **decision score**, không phải xác suất FALL. Score này được so sánh với threshold khi tạo nhãn dự đoán.

### 4.3. RBF SVM

RBF SVM sử dụng cùng 34 đặc trưng và scaler với Linear SVM, nhưng dùng **kernel RBF** để xây dựng ranh giới phân loại phi tuyến. Cấu hình huấn luyện là:

```python
SVC(
    kernel="rbf",
    C=1,
    gamma="scale",
    class_weight="balanced",
    cache_size=512,
    probability=False,
)
```

Checkpoint được lưu tại [`artifacts/svm/rbf_svm_local_full.joblib`](../artifacts/svm/rbf_svm_local_full.joblib), với **4.391 support vectors** (3.208 thuộc lớp 0 và 1.183 thuộc lớp 1). Do `probability=False`, mô hình sử dụng `decision_function()` để trả score và không tạo xác suất qua `predict_proba()`.

### 4.4. CNN1D

Khác với ba mô hình trên, CNN1D nhận trực tiếp chuỗi tín hiệu `(N, 200, 6)`. Trước các lớp tích chập, dữ liệu được chuyển thành `(N, 6, 200)` để phù hợp với định dạng đầu vào `Conv1d` của PyTorch.

Kiến trúc được định nghĩa tại [`src/cnn1d_model.py`](../src/cnn1d_model.py):

```text
Input: (N, 200, 6)
  → đổi chiều: (N, 6, 200)
  → Conv1d(6 → 32, kernel=5) + ReLU
  → Conv1d(32 → 32, kernel=3) + ReLU
  → MaxPool1d(2)
  → Conv1d(32 → 64, kernel=3) + ReLU
  → Conv1d(64 → 64, kernel=3) + ReLU
  → MaxPool1d(2)
  → Flatten
  → Linear(3200 → 64) + ReLU
  → Dropout(p=0.3)
  → Linear(64 → 1)
  → Logit FALL
```

Mạng được huấn luyện bằng **Adam** với learning rate `0,001`, weight decay `0,0001`, batch size `64` và tối đa `30` epoch. Early stopping dừng quá trình huấn luyện nếu Validation loss không cải thiện trong `5` epoch liên tiếp. Lần chạy đã lưu kết thúc sau **15 epoch**, trong đó checkpoint tốt nhất thuộc **epoch 10**.

Đầu ra trực tiếp của mạng là **logit**. Khi suy luận, pipeline áp dụng hàm sigmoid để thu score FALL trong khoảng từ 0 đến 1. Trọng số mô hình tốt nhất được lưu tại [`artifacts/cnn1d/cnn1d_best.pth`](../artifacts/cnn1d/cnn1d_best.pth).

### 4.5. Xử lý mất cân bằng lớp

Dữ liệu Train có **101.495 window NOT FALL** và **2.906 window FALL**. Nếu không tính đến sự chênh lệch này, mô hình có thể ưu tiên dự đoán lớp xuất hiện nhiều hơn.

Với Random Forest và hai SVM, đồ án sử dụng `class_weight="balanced"` để tăng trọng số của lớp hiếm trong quá trình huấn luyện. CNN1D dùng `BCEWithLogitsLoss` với trọng số cho lớp FALL:

$$
\text{pos\_weight}=\frac{N_{\text{NOT FALL}}}{N_{\text{FALL}}}
=\frac{101495}{2906}\approx34{,}926.
$$

Các cách trên thay đổi **mức đóng góp của từng lớp vào quá trình học**, chứ không loại bỏ các window NOT FALL. Toàn bộ **104.401 window Train** vẫn được sử dụng để huấn luyện theo chính sách M2.6.

## 5. Score, threshold và checkpoint

### 5.1. Cách tạo score và nhãn dự đoán

Bốn mô hình trả score bằng những cách khác nhau:

| Mô hình | Hàm tạo score | Threshold mặc định |
|---|---|---:|
| Random Forest | `predict_proba()` lấy score lớp FALL | 0,5 |
| Linear SVM | `decision_function()` | 0 |
| RBF SVM | `decision_function()` | 0 |
| CNN1D | `sigmoid(logit)` | 0,5 |

Score của SVM là **giá trị quyết định có dấu**, không phải xác suất. Score của Random Forest và sigmoid(CNN1D) nằm trong khoảng 0–1, nhưng không vì thế mà mặc định chúng đã được hiệu chuẩn xác suất cho dữ liệu ngoài thực tế.

Sau bước huấn luyện, đồ án lựa chọn threshold riêng cho từng mô hình **dựa trên Validation**, với mục tiêu window Recall của lớp FALL đạt ít nhất 95% và số false positive thấp nhất trong các ngưỡng thỏa điều kiện. Ngưỡng cuối cùng được lưu trong [`validation_threshold_analysis.json`](../artifacts/evaluation/validation_threshold_analysis.json) và giữ nguyên khi đánh giá Test. Các bảng chỉ số và phân tích chi tiết nằm trong [tài liệu kết quả M3](03_ket_qua_m3.md).

### 5.2. Sử dụng checkpoint đã huấn luyện

Các checkpoint của Random Forest, Linear SVM và RBF SVM được lưu dưới dạng `.joblib`. Chúng chứa mô hình đã huấn luyện, cấu hình, tên đặc trưng theo đúng thứ tự và kết quả Validation baseline. Bundle của hai SVM còn lưu scaler 34 đặc trưng đã sử dụng; [`feature_scaler.joblib`](../artifacts/svm/feature_scaler.joblib) là bản scaler gốc fit trên Train.

Checkpoint CNN1D có định dạng `.pth`, chứa `state_dict`, thứ tự kênh, kích thước đầu vào, cấu hình huấn luyện và kết quả Validation. Khi sử dụng lại mô hình, cần nạp đúng checkpoint và thực hiện đúng các bước tiền xử lý tương ứng; **không cần huấn luyện lại chỉ để dự đoán**.

Để hạn chế sai khác giữa các mô hình khi đánh giá, [`load_scores()`](../src/evaluation.py) được dùng trong các script đánh giá. Hàm kiểm tra thứ tự kênh/đặc trưng, thực hiện trích xuất và chuẩn hóa cần thiết, nạp mô hình rồi trả về score của từng window theo đúng thứ tự trong dữ liệu đã nạp. Nhãn `y` và metadata chỉ được dùng sau đó để tính metric hoặc phân tích event; chúng không được đưa vào mô hình để tạo score.

Hai script [`evaluate_events_validation.py`](../scripts/evaluation/evaluate_events_validation.py) và [`evaluate_final_test.py`](../scripts/evaluation/evaluate_final_test.py) sử dụng chung quy tắc đánh giá event trong `src/evaluation.py`. Kết quả Test chính thức đã lưu ở [`final_test_evaluation.json`](../artifacts/evaluation/final_test_evaluation.json); không cần chạy lại Test để đọc hoặc báo cáo kết quả.

## 6. Các file source cần tham khảo

Để theo dõi toàn bộ phần mô hình M3, có thể đọc source theo trình tự sau:

| File | Vai trò |
|---|---|
| [`src/final_binary_pipeline.py`](../src/final_binary_pipeline.py) | Nạp dữ liệu `X`, nhãn `y` và metadata từ M2/M2.6 |
| [`src/feature_engineering.py`](../src/feature_engineering.py) | Tính 34 đặc trưng theo đúng thứ tự `FEATURE_NAMES` |
| [`tests/test_feature_engineering.py`](../tests/test_feature_engineering.py) | Kiểm tra công thức, shape và thứ tự đặc trưng |
| [`scripts/training/prepare_svm_scaler.py`](../scripts/training/prepare_svm_scaler.py) | Fit và lưu scaler 34 đặc trưng bằng Train |
| [`scripts/training/train_random_forest.py`](../scripts/training/train_random_forest.py) | Huấn luyện và lưu Random Forest |
| [`scripts/training/train_linear_svm.py`](../scripts/training/train_linear_svm.py) | Huấn luyện và lưu Linear SVM |
| [`scripts/training/train_rbf_svm_local.py`](../scripts/training/train_rbf_svm_local.py) | Huấn luyện và lưu RBF SVM |
| [`src/cnn1d_model.py`](../src/cnn1d_model.py) | Định nghĩa kiến trúc CNN1D |
| [`scripts/training/train_cnn1d.py`](../scripts/training/train_cnn1d.py) | Huấn luyện CNN1D và lưu checkpoint tốt nhất |
| [`src/evaluation.py`](../src/evaluation.py) | Tạo score và đánh giá kết quả window/event dùng chung |
| [`scripts/evaluation/analyze_validation_thresholds.py`](../scripts/evaluation/analyze_validation_thresholds.py) | Phân tích và chọn threshold trên Validation |
| [`scripts/evaluation/evaluate_events_validation.py`](../scripts/evaluation/evaluate_events_validation.py) | Đánh giá phát hiện sự kiện trên Validation |
| [`scripts/evaluation/evaluate_final_test.py`](../scripts/evaluation/evaluate_final_test.py) | Đánh giá Test cuối với checkpoint và threshold đã khóa |

Các script huấn luyện không cần chạy lại khi chỉ muốn đọc kết quả hoặc thử suy luận bằng checkpoint hiện có. Ba JSON đánh giá chính thức trong `artifacts/evaluation/` lần lượt lưu phân tích threshold, event Validation và Test. Ngoài ra, các thử nghiệm inference latency và `n_jobs` được trình bày riêng trong [tài liệu kết quả M3](03_ket_qua_m3.md).