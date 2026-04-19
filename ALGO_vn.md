# ALGO.md — Tài liệu Thuật toán, Kỹ thuật & Tech Stack

**Dự án:** Datathon 2026 — Biến Dữ liệu thành Giải pháp Kinh doanh
**Phạm vi:** Tất cả các bước từ tải CSV thô đến mô hình dự báo và biểu đồ EDA
**Tiêu chí:** Mỗi biểu đồ được ghi chú theo 4 tầng phân tích:
- **Mô tả (Descriptive)** — Điều gì đã xảy ra? (thống kê tổng hợp, nhận diện xu hướng)
- **Chẩn đoán (Diagnostic)** — Tại sao nó xảy ra? (tương quan, phân khúc, nguyên nhân gốc)
- **Dự báo (Predictive)** — Điều gì sẽ xảy ra? (dự báo, chấm điểm rủi ro)
- **Đề xuất (Prescriptive)** — Chúng ta nên làm gì? (khuyến nghị hành động cụ thể)

---

## Mục lục

1. [Tiền xử lý dữ liệu & Tải dữ liệu](#1-tiền-xử-lý-dữ-liệu--tải-dữ-liệu)
2. [Kiểm toán dữ liệu](#2-kiểm-toán-dữ-liệu)
3. [Bảng Phân tích Marts (Kỹ thuật Dữ liệu)](#3-bảng-phân-tích-marts-kỹ-thuật-dữ-liệu)
4. [Kỹ thuật Đặc trưng (Pipeline Dự báo)](#4-kỹ-thuật-đặc-trưng-pipeline-dự-báo)
5. [Các Mô hình Cơ sở (Baseline)](#5-các-mô-hình-cơ-sở-baseline)
6. [Các Mô hình Học máy](#6-các-mô-hình-học-máy)
7. [Pipeline Dự báo Đệ quy](#7-pipeline-dự-báo-đệ-quy)
8. [Biểu đồ EDA — Mục đích Phân tích & Cách xây dựng](#8-biểu-đồ-eda--mục-đích-phân-tích--cách-xây-dựng)

---

## 1. Tiền xử lý dữ liệu & Tải dữ liệu

### Tech Stack
- **Thư viện:** `pandas` — đọc CSV với parse date
- **Pattern:** Một hàm loader cho mỗi bảng thô trong `src/preprocess.py`

### Kỹ thuật: Tải CSV có kiểu với `parse_dates`
Mỗi hàm loader sử dụng `pd.read_csv(..., parse_dates=[...])` để ép kiểu cột ngày ngay lúc đọc, ngăn lỗi ép kiểu downstream.

```python
# Ví dụ từ src/preprocess.py
def load_sales(train=True):
    path = SALES_FILE if train else SAMPLE_SUBMISSION_FILE
    df = pd.read_csv(path, parse_dates=["Date"])
    return df
```

- `load_sales(train=False)` tải `sample_submission.csv` — chỉ dùng để lấy **schema đầu ra** (cột Date, Revenue, COGS). Không bao giờ dùng làm feature huấn luyện.
- `set_seed()` áp dụng `random.seed`, `np.random.seed`, và `torch.manual_seed` để đảm bảo reproducibility.

### Các bảng được tải
| Hàm | File | Khóa chính | Ghi chú |
|---|---|---|---|
| `load_products` | products.csv | product_id | Có price, cogs theo sản phẩm |
| `load_customers` | customers.csv | customer_id | Có signup_date, dữ liệu địa lý |
| `load_orders` | orders.csv | order_id | Có customer_id, order_date |
| `load_order_items` | order_items.csv | order_item_id | Có quantity, unit_price, discount |
| `load_payments` | payments.csv | order_id | Có installments |
| `load_promotions` | promotions.csv | promo_id | Có start/end dates, discount |
| `load_returns` | returns.csv | return_id | Có refund_amount |
| `load_shipments` | shipments.csv | order_id | Có ship/delivery dates |
| `load_reviews` | reviews.csv | review_id | Có rating |
| `load_inventory` | inventory.csv | snapshot_date + product_id | Ảnh chụp hàng tháng |
| `load_web_traffic` | web_traffic.csv | (date, traffic_source) | Có sessions, bounce_rate |
| `load_geography` | geography.csv | zip | Có region, district |

---

## 2. Kiểm toán dữ liệu

### Tech Stack
- `pandas` — `.isnull()`, `.duplicated()`, `.describe()`
- `matplotlib` — biểu đồ so sánh hai trục y

### Các kỹ thuật áp dụng

**a) Kiểm tra Null (>5%)**
Duyệt tất cả 15 bảng, tính `(null_count / total_rows) * 100`, đánh dấu cột vượt ngưỡng 5%.

**b) Kiểm tra Phạm vi Ngày**
So sánh tất cả cột ngày với khoảng kỳ vọng `[2012-07-04, 2022-12-31]`. Mọi dòng ngoài khoảng này được đánh dấu.

**c) Kiểm tra Tính Duy nhất Khóa Chính**
Áp dụng `.duplicated(subset=[pk])` cho từng bảng. 0 bản ghi trùng lặp = PK đã được xác minh.

**d) Kiểm tra Tính toàn vẹn Khóa Ngoại**
Dùng phép trừ `set()` để xác minh:
- `orders ↔ payments`: nên là 1:1 (các tập order_id giống hệt nhau)
- `orders ↔ returns`: 1:0 hoặc nhiều
- `orders ↔ shipments`: 1:0 hoặc 1
- `products ↔ inventory`: 1:nhiều

**e) Kiểm tra Ràng buộc**
- `cogs >= price` → 0 vi phạm
- `quantity <= 0` trong order_items → 0 vi phạm
- `Revenue < 0` hoặc `COGS < 0` trong sales.csv → 0 vi phạm

**f) Kiểm tra Tính Nhất quán của sales.csv**
Tái tạo Revenue hàng ngày từ `order_items.quantity * order_items.unit_price` và so sánh hệ số tương quan xu hướng với `sales.csv Revenue`. Tương quan cao xác nhận các bảng giao dịch nhất quán với dữ liệu sales đã tổng hợp.

---

## 3. Bảng Phân tích Marts (Kỹ thuật Dữ liệu)

### Tech Stack
- `pandas` — `.merge()`, `.groupby().agg()`, `.rename()`
- Mục đích: tạo các bảng denormalized, sẵn sàng phân tích

### Định nghĩa các Mart

#### `fact_orders`
```
orders + customers (đổi tên: zip→customer_zip, city→customer_city) + geography (zip→delivery_zip)
```
- **Khóa chính:** `order_id` (kế thừa từ `orders.csv`)
- Mục đích: ngữ cảnh đơn hàng đầy đủ với nhân khẩu học khách hàng và địa lý giao hàng
- Các cột quan trọng: order_id, customer_id, delivery_region, delivery_district, payment_method, order_status
- **Quan trọng:** Hai bảng nguồn có cột `zip` — `customers.zip` được đổi tên thành `customer_zip` trước khi merge để tránh xung đột hậu tố `_x`/`_y`

#### `fact_order_items`
```
order_items + products (category, segment, size, price, cogs) + orders (order_date) + fact_orders (delivery_region)
```
- **Khóa chính:** `order_item_id` (kế thừa từ `order_items.csv`)
- Mục đích: chi tiết giao dịch từng dòng với thuộc tính sản phẩm và địa lý
- Tính toán: `line_revenue = quantity × unit_price`, `line_cogs = quantity × cogs`

#### `fact_returns`
```
returns + products (category, segment, size, price, cogs)
```
- **Khóa chính:** `return_id` (kế thừa từ `returns.csv`)
- Mục đích: các sự kiện trả hàng với metadata sản phẩm cho phân tích tỷ lệ trả hàng
- Các cột quan trọng: `return_quantity` và `refund_amount` để ước tính chi phí

#### `fact_daily_revenue`
```
fact_order_items.groupby(order_date).agg(
    total_revenue=sum(line_revenue),
    total_cogs=sum(line_cogs),
    total_discount=sum(line_discount),
    order_count=nunique(order_id),
    item_count=sum(quantity)
)
```
- **Khóa chính:** `date` (order_date) — độ chi tiết ngày, một dòng mỗi ngày
- Mục đích: tín hiệu revenue hàng ngày dùng trực tiếp làm biến mục tiêu dự báo

#### `fact_customer_behavior`
```
orders.groupby(customer_id).agg(first_order_date, last_order_date, total_orders)
```
- **Khóa chính:** `customer_id` (kế thừa từ `customers.csv`)
- Mục đích: hành vi cấp khách hàng cho phân tích giữ chân và cohort (Q1 MCQ)

#### `fact_web_traffic_daily`
```
web_traffic.groupby(date).agg(total_sessions, total_page_views, avg_bounce_rate, avg_session_duration)
```
- **Khóa chính:** `date` — tổng hợp theo ngày, một dòng mỗi ngày
- Ghi chú: `web_traffic.csv` **không có** cột `conversion_rate` — đây là fact được xác nhận khi audit

#### `fact_web_traffic_by_source`
```
web_traffic.copy()  # giữ nguyên độ chi tiết đầy đủ
```
- **Khóa chính:** composite (`date`, `traffic_source`) — giữ tất cả các dòng và cột gốc từ `web_traffic.csv`
- Mục đích: phân tích traffic theo nguồn cho attibution kênh

#### `fact_inventory_monthly_shift`
```
inventory: snapshot_date → feature_date = ngày đầu tiên của THÁNG SAU
groupby(feature_date): mean(fill_rate, stockout_flag, sell_through_rate, stockout_days, overstock_flag, reorder_flag)
```
- **Khóa chính:** `date` (feature_date) — độ chi tiết tháng, một dòng mỗi tháng
- **Kỹ thuật quan trọng:** Ảnh chụp inventory hàng tháng được dịch 1 tháng để ngăn **rò rỉ dữ liệu (data leakage)**. Ảnh chụp ngày 2022-10-31 đại diện cho dữ liệu tháng 10 và chỉ dùng được làm feature từ 2022-11-01 trở đi.
- Mục đích: các chỉ báo sức khỏe inventory trễ 1 tháng cho dự báo

#### `fact_daily_all`
```
fact_daily_revenue + fact_web_traffic_daily + fact_inventory_monthly_shift + sales.csv (Revenue, COGS)
```
- **Khóa chính:** `date` — bảng master theo ngày, một dòng mỗi ngày
- Mục đích: bảng master denormalized kết hợp revenue, traffic, và inventory cho EDA và vẽ biểu đồ

---

## 4. Kỹ thuật Đặc trưng (Pipeline Dự báo)

### Tech Stack
- `pandas` — datetime accessor `.dt`, `.shift()`, `.rolling()`, `.merge()`
- `numpy` — tính toán Fourier terms

### Tất cả Hàm Đặc trưng (trong `src/features.py`)

#### `add_calendar_features(df, date_col)`
Tạo: `day_of_week`, `day_of_month`, `week_of_year`, `month`, `quarter`, `year`, `is_weekend`, `is_month_start`, `is_month_end`
- Nguồn: `pd.to_datetime(df[date_col]).dt.*`
- Mục đích: bắt các mẫu tính theo tuần/tháng/quý

#### `add_lag_features(df, target_col, lags=[1, 7, 14, 28, 56, 365])`
Tạo: `lag_1`, `lag_7`, `lag_14`, `lag_28`, `lag_56`, `lag_365`
- Nguồn: `df[target_col].shift(lag)`
- Mục đích: bộ nhớ tự hồi quy — các giá trị gần đây là bộ dự đoán mạnh nhất
- **Rủi ro rò rỉ:** Tất cả lag features dùng `.shift()` nên không có dữ liệu tương lai rò rỉ vào hiện tại

#### `add_rolling_features(df, target_col, windows=[7, 28, 90])`
Tạo: `rolling_mean_7`, `rolling_std_7`, `rolling_mean_28`, `rolling_std_28`, `rolling_mean_90`, `rolling_std_90`
- Nguồn: `df[target_col].shift(1).rolling(w).mean()/std()`
- Mục đích: các chỉ báo xu hướng và biến động
- **Quan trọng:** `.shift(1)` đảm bảo chỉ dùng dữ liệu quá khứ — không rò rỉ

#### `add_trend_features(df, start_date="2012-07-04")`
Tạo: `days_since_start` (chỉ số thời gian tuyến tính), `yoy_diff` (chênh lệch cùng kỳ năm ngoái)
- Mục đích: xu hướng tăng trưởng tuyến tính và thay đổi cùng kỳ năm ngoái

#### `add_fourier_features(df, date_col)`
Tạo 10 terms:
- `sin_annual_k`, `cos_annual_k` cho k = 1..5 (bắt tính theo mùa phức tạp hơn dummy month)
- `sin_weekly_k`, `cos_weekly_k` cho k = 1..2 (bắt biến đổi trong tuần)
- Công thức: `sin(2πkt / period)` với `period = 365.25` (theo năm) hoặc `7` (theo tuần)
- Mục đích: bắt tính theo mùa mượt mà, liên tục — ít overfitting hơn 11 biến dummy tháng

#### `add_vietnamese_holidays(df, date_col)`
Tạo: `tet_holiday` (cửa sổ 10 ngày TET từ mùng 1-10 tháng 1), `independence_day` (02/09), `kings_holiday` (tháng 2-3), `may_day` (01/05), `new_year_eve` (31/12), `is_holiday` (flag kết hợp)
- Mục đích: bắt đợt tăng đột biến nhu cầu (TET) và giảm (ngày lễ quốc gia)
- **Hạn chế:** Căn chỉnh ngày nghỉ lịch âm chỉ mang tính xấp xỉ — không tính đến dịch chuyển âm lịch theo năm

#### `add_promo_features(df, promo_df, date_col)`
Tạo: `promo_count` (số khuyến mãi đang hoạt động trong tháng đó)
- Nguồn: `promotions.groupby(promo_month).size()`
- Mục đích: tín hiệu cường độ khuyến mãi cho kỳ đó

#### `add_yoy_growth(df, target_col, date_col)`
Tạo: `yoy_growth` (% thay đổi cùng kỳ năm ngoái), `yoy_growth_7d_avg` (đã làm mượt)
- Công thức: `df[target_col].pct_change(periods=365)`
- Mục đích: chỉ báo đà tăng trưởng

#### `build_feature_matrix(...)`
Điều phối tất cả các hàm đặc trưng vào một lệnh gọi duy nhất. Trả về DataFrame sắp xếp theo ngày với tất cả đặc trưng đã thêm.

---

## 5. Các Mô hình Cơ sở (Baseline)

### Tech Stack
- `numpy`, `pandas`, `sklearn.linear_model.Ridge`

### Các mô hình đã triển khai (trong `src/train.py`)

#### `NaiveBaseline` — Giá trị cuối cùng mang theo
```python
def fit(self, X, y):
    self.last_value = float(y.iloc[-1])
def predict(self, X):
    return np.full(len(X), self.last_value)
```
- Mục đích: lower bound suy biến. Mọi mô hình hữu ích phải đánh bại cái này.
- Điểm mạnh: độ phức tạp bằng 0. Điểm yếu: bỏ qua mọi mùa vụ và xu hướng.

#### `SeasonalNaive` — Cùng ngày trong năm từ 1 năm trước
```python
# Trong recursive CV: predict = y_train.iloc[-365 + (i % 365)]
# Trong inference: predict = history.iloc[-365]
```
- Mục đích: bắt tính theo mùa hàng năm mà không cần fit mô hình
- Điểm mạnh: baseline mạnh cho dữ liệu có tính theo mùa. Điểm yếu: cần lag_365 (tức >=365 ngày lịch sử).

#### `WeekdayAverage` — Revenue trung bình theo thứ trong tuần (8 tuần gần nhất)
```python
def fit(self, X, y):
    train_df = X.copy(); train_df["y"] = y.values
    last_8w = train_df.tail(56)  # 8 tuần
    self.weekday_avg = last_8w.groupby("day_of_week")["y"].mean()
```
- Mục đích: bắt mẫu theo tuần (VD: cuối tuần vs ngày thường) với trọng số gần đây
- Điểm mạnh: đơn giản, có thể diễn giải. Điểm yếu: bỏ qua ảnh hưởng ngày trong năm.

#### `CalendarRidge` — Ridge Regression trên Calendar + Fourier Features
```python
# Features: tất cả calendar dummies + Fourier terms (không có lag/rolling)
model = Ridge(alpha=1.0)
```
- Mục đích: phân rã tuyến tính các mẫu theo mùa
- Điểm mạnh: regularized, dự đoán ổn định. Điểm yếu: không bắt được động lực tự hồi quy.

---

## 6. Các Mô hình Học máy

### Tech Stack
- **Thư viện:** `lightgbm` (gradient boosting decision tree)
- **Giải thích mô hình:** `shap` (TreeExplainer)
- **Xác thực:** Cross-validation mở rộng theo thời gian

### Cấu hình LightGBM

```python
params = {
    "objective": "regression",
    "metric": "mae",
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 8,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}
```

| Tham số | Giá trị | Lý do |
|---|---|---|
| `objective` | regression | Biến mục tiêu liên tục Revenue/COGS |
| `metric` | mae | Chỉ số đánh giá của cuộc thi |
| `n_estimators` | 2000 | Với early stopping (patience=50) |
| `learning_rate` | 0.05 | Cân bằng tốc độ và độ chính xác |
| `num_leaves` | 31 | Mặc định; giới hạn độ phức tạp cây |
| `max_depth` | 8 | Ngăn overfitting |
| `subsample` | 0.8 | Row subsampling cho regularization |
| `colsample_bytree` | 0.8 | Column subsampling cho decorrelation |

**Categorical features:** `day_of_week`, `month`, `quarter`, `is_weekend`, `is_month_start`, `is_month_end`, `is_holiday` — truyền dưới dạng categorical native của LightGBM để tìm split tối ưu.

**Xử lý NaN:** LightGBM xử lý NaN native (dùng conditional splits) — không cần imputation cho các mô hình tree-based.

### Cross-Validation Mở rộng theo Thời gian

**3 folds:**
| Fold | Kết thúc Train | Giai đoạn Validation | Mục đích |
|---|---|---|---|
| 1 | 2019-12-31 | 2020-01-01 → 2020-12-31 | Test trên năm trước COVID |
| 2 | 2020-12-31 | 2021-01-01 → 2021-12-31 | Test trên năm phục hồi COVID |
| 3 | 2021-12-31 | 2022-01-01 → 2022-12-31 | Test trên năm gần nhất |

**Nguyên tắc:** Validation luôn chỉ dùng dữ liệu trước thời điểm bắt đầu validation. Không shuffling. Không rò rỉ dữ liệu tương lai.

### Đánh giá Đệ quy (Autoregressive) trong CV

CV tiêu chuẩn **lạc quan (optimistically biased)** vì nó feed ground-truth lag values cho model trong validation. Dự báo thực tế không thể làm vậy. CV đệ quy mô phỏng chính xác dự báo thực tế:

```python
for i in range(len(X_val)):
    row = X_val.iloc[i]  # features có sẵn tại thời điểm i
    # Cập nhật lag columns dùng các giá trị ĐÃ DỰ ĐOÁN trước đó
    for lag_col in lag_cols:
        lag_num = int(lag_col.split("_")[1])
        row[lag_col] = predicted_values[-lag_num]  # feed back predictions
    pred = model.predict([row])
    predictions.append(pred)
```

Điều này đảm bảo rằng đến ngày 100 của validation, model đang hoạt động với các dự đoán của chính nó từ ngày 1-99 — đúng như trong production.

### SHAP Explainability

```python
explainer = shap.TreeExplainer(lgb_model_rev)
shap_values = explainer.shap_values(X_rev)
shap.summary_plot(shap_values, X_rev, plot_type="dot")   # beeswarm
shap.summary_plot(shap_values, X_rev, plot_type="bar")   # bar
```

- **Beeswarm:** Mỗi chấm = một mẫu. Vị trí trục x = tác động lên dự đoán. Màu = giá trị feature (đỏ=cao, xanh=thấp). Hiển thị hướng tác động.
- **Bar:** Mean |SHAP| — tầm quan trọng feature toàn cục. Xác định features nào drive predictions nhiều nhất.

---

## 7. Pipeline Dự báo Đệ quy

### Tech Stack
- `pandas` — tạo date range, xây dựng feature row
- `numpy` — cập nhật lag/rolling vectorized
- `lightgbm` — suy luận mô hình cuối

### Thuật toán `recursive_forecast`

```
Input: trained model, historical DataFrame, start_date, end_date
Output: DataFrame với Date và Revenue/COGS dự đoán

1. Khởi tạo last_values = list(historical[target_col].values)
2. Với mỗi ngày dự báo d trong [start_date, end_date]:
   a. Xây dựng feature row cho ngày d dùng:
      - Calendar features: tính trực tiếp từ d
      - Lag features: last_values[-lag_num]
      - Rolling features: tính từ cửa sổ last_values
      - YoY growth: tính từ last_values
   b. Dự đoán: pred = model.predict(feature_row)
   c. Thêm pred vào predictions
   d. Thêm pred vào last_values  # feed vào lags của lần lặp tiếp
3. Trả về DataFrame(Date, target_col)
```

**Tính chất:**
- **Tự hồi quy:** Mỗi dự đoán trở thành input cho dự đoán tiếp theo
- **Không dùng tương lai:** Tất cả features tại ngày d chỉ dùng `last_values` (lịch sử đến d-1)
- **Xử lý tầm nhìn 548 ngày:** Model không bao giờ hết lagged history vì `last_values` liên tục được mở rộng bằng predictions

### Logic Chọn Mô hình

```python
if cv_results['SeasonalNaive']['mae'] < cv_results['LightGBM']['mae']:
    dùng Seasonal Naive cho Revenue
else:
    dùng LightGBM cho Revenue

# COGS luôn dùng LightGBM (không giả định mạnh mùa vụ)
dùng LightGBM cho COGS
```

Lý do: Nếu baseline seasonal naive đánh bại LightGBM trên recursive CV, tức là tích lũy lỗi autoregressive trong LightGBM qua tầm nhìn 548 ngày lớn hơn lợi ích in-sample của nó. Seasonal Naive ổn định hơn với error propagation dài.

### Tạo Submission

```python
submission = build_submission(rev_forecast, cogs_forecast, sample_sub)
submission['Revenue'] = clip(submission['Revenue'], lower=0)
submission['COGS'] = clip(submission['COGS'], lower=0)
submission.to_csv(SUBMISSION_FILE)
```

Kiểm tra validation:
- Tên cột khớp `sample_submission.csv` chính xác
- Số dòng khớp `sample_submission.csv` chính xác (549 dòng)
- Zero giá trị NaN
- Tất cả giá trị >= 0

---

## 8. Biểu đồ EDA — Mục đích Phân tích & Cách xây dựng

Tất cả biểu đồ được tạo trong `notebooks/04_eda.ipynb` dùng `matplotlib` + `seaborn`. Tường thuật: *Tăng trưởng revenue bị kìm hãm bởi ba ma sát: traffic chất lượng thấp, giảm biên lợi nhuận từ khuyến mãi, và tổn thất vận hành từ trả hàng và hết hàng.*

---

### Biểu đồ 1 — Xu hướng Revenue & COGS Hàng tháng (2012–2022)

| Tiêu chí | Mô tả |
|---|---|
| **Mô tả (Descriptive)** | Biểu đồ đường hai trục y thể hiện Revenue và COGS hàng tháng trong 10 năm. Nhận diện đà tăng trưởng tổng thể, các đỉnh mùa vụ (tháng 11-12), và đáy COVID vào tháng 3-4/2020. |
| **Chẩn đoán (Diagnostic)** | Đường COGS đi sát Revenue — divergence cho thấy giai đoạn biên nén. Annotate tốc độ tăng trưởng cùng kỳ năm ngoái để xác định khi nào đà tăng tốc hoặc chậm lại. |
| **Dự báo (Predictive)** | Độ dốc xu hướng + mẫu mùa vụ là đầu vào cho `days_since_start` (trend) và Fourier terms của mô hình dự báo. |
| **Đề xuất (Prescriptive)** | Biên nén kéo dài → xem lại chiến lược giá. Đỉnh mùa vụ → dự trữ inventory trước. |

**Cách xây dựng:**
```python
monthly = sales.set_index('Date').resample('M').sum()
fig, ax = plt.subplots(figsize=(14, 5))
monthly['Revenue'].plot(ax=ax, label='Revenue', color='steelblue')
monthly['COGS'].plot(ax=ax, label='COGS', color='tomato')
```

---

### Biểu đồ 2 — Heatmap Tính theo Mùa (Revenue theo Tháng × Năm)

| Tiêu chí | Mô tả |
|---|---|
| **Mô tả (Descriptive)** | Heatmap: hàng = năm (2012–2022), cột = tháng (1–12), màu = tổng Revenue hàng tháng. Ngay lập tức thấy đỉnh tháng 11-12 và mùa hè trầm lắng. |
| **Chẩn đoán (Diagnostic)** | Gradient màu qua các năm cho thấy mẫu mùa vụ đang mạnh lên hay yếu đi. TET (tháng 1-2) hiện thành cụm phụ. |
| **Dự báo (Predictive)** | Profile mùa vụ (trung bình cột) làm đầu vào cho Seasonal Naive và WeekdayAverage baseline. |
| **Đề xuất (Prescriptive)** | Đỉnh tháng 11 mạnh → kế hoạch dự trữ inventory 6 tuần trước. Hiệu ứng mùa vụ giảm → đa dạng hóa sang các danh mục không theo mùa. |

**Cách xây dựng:**
```python
pivot = monthly.reset_index().pivot_table(values='Revenue', index='year', columns='month')
sns.heatmap(pivot, annot=True, fmt='.0f', cmap='YlOrRd')
```

---

### Biểu đồ 3 — Tỷ trọng Revenue theo Danh mục qua các Năm (Stacked Bar)

| Tiêu chí | Mô tả |
|---|---|
| **Mô tả (Descriptive)** | Stacked bar: mỗi cột = một năm, các phân đoạn = đóng góp revenue theo danh mục sản phẩm. Cho thấy sự tiến hóa mix danh mục theo thời gian. |
| **Chẩn đoán (Diagnostic)** | Chiều cao phân đoạn thay đổi cho thấy danh mục nào tăng trưởng vs suy giảm. Phân đoạn danh mục A tăng kèm phân đoạn B giảm → hiệu ứng thay thế danh mục. |
| **Dự báo (Predictive)** | Tốc độ tăng trưởng theo danh mục thông tin về weight cho dự báo chi tiết theo danh mục nếu chia nhỏ. |
| **Đề xuất (Prescriptive)** | Danh mục kém hiệu quả → đánh giá hỗ trợ khuyến mãi hoặc loại bỏ. Danh mục tăng trưởng → đầu tư inventory và marketing. |

**Cách xây dựng:**
```python
fact_items['line_revenue'] = fact_items['quantity'] * fact_items['unit_price']
fact_items['year'] = pd.to_datetime(fact_items['order_date']).dt.year
rev_by_cat_year = fact_items.groupby(['year','category'])['line_revenue'].sum().unstack(fill_value=0)
rev_by_cat_year.plot(kind='bar', stacked=True, ax=ax, colormap='tab10')
```

---

### Biểu đồ 4 — Biên Lợi nhuận Gộp theo Danh mục và Phân khúc (Grouped Bar)

| Tiêu chí | Mô tả |
|---|---|
| **Mô tả (Descriptive)** | Grouped bar: trục x = danh mục sản phẩm, nhóm cột = phân khúc (standard, premium...), trục y = biên lợi nhuận gộp trung bình. Cho thấy dòng sản phẩm nào sinh lời nhất. |
| **Chẩn đoán (Diagnostic)** | Biên lợi nhuận gộp = (price − cogs) / price. Cột cao = sản phẩm biên cao. So sánh phân khúc trong cùng danh mục cho thấy tiềm năng premium hóa. |
| **Dự báo (Predictive)** | Ước tính biên theo danh mục làm đầu vào cho mô hình COGS và dự báo biên lợi nhuận gộp. |
| **Đề xuất (Prescriptive)** | Danh mục biên thấp → đàm phán lại cogs với nhà cung cấp hoặc tăng giá khuyến mãi. Danh mục biên cao → tăng độ sâu inventory và chi tiêu marketing. |

**Cách xây dựng:**
```python
products['gross_margin'] = (products['price'] - products['cogs']) / products['price']
margin_data = products.groupby(['category','segment'])['gross_margin'].mean().unstack()
margin_data.plot(kind='bar', ax=ax, colormap='tab10')
```

---

### Biểu đồ 5 — Độ Sâu Khuyến mãi vs. Khối lượng Đơn hàng (Scatter)

| Tiêu chí | Mô tả |
|---|---|
| **Mô tả (Descriptive)** | Scatter plot: trục x = giá trị discount trung bình mỗi chiến dịch, trục y = khối lượng đơn hàng trong kỳ chiến dịch, kích thước điểm = giá trị đơn hàng trung bình. |
| **Chẩn đoán (Diagnostic)** | Độ dốc dương → promo có hiệu quả; độ dốc bằng phẳng hoặc âm → diminishing returns hoặc channel stuffing. |
| **Dự báo (Predictive)** | Historical promo-response elasticity thông tin feature `promo_count` trong mô hình dự báo. |
| **Đề xuất (Prescriptive)** | Chiến dịch discount cao driving volume nhưng giảm margin nhiều hơn tỷ lệ → cân bằng về discount vừa phải với thời gian dài hơn. |

**Ghi chú:** Ngôn ngữ: *"quan sát thấy mối liên hệ"* — không phải *"độ co giãn nhân quả"* — vì dữ liệu không kiểm soát confounders (tính theo mùa, kênh marketing, mix danh mục sản phẩm).

**Cách xây dựng:**
```python
# Merge fact_orders với promotions để lấy stats cấp chiến dịch
# Tổng hợp: discount trung bình theo chiến dịch → order_count trong kỳ → giá trị đơn TB
merged = promo_periods.merge(order_counts, left_on='period', right_on='date')
plt.scatter(merged['avg_discount'], merged['order_count'],
           s=merged['avg_order_value'], alpha=0.6)
```

---

### Biểu đồ 6 — Tỷ lệ Trả hàng theo Danh mục và Kích thước (Grouped Bar)

| Tiêu chí | Mô tả |
|---|---|
| **Mô tả (Descriptive)** | Grouped bar: trục x = danh mục sản phẩm, các cột = tỷ lệ trả hàng theo kích thước. Nổi bật danh mục và kích thước có tỷ lệ trả hàng cao bất thường. |
| **Chẩn đoán (Diagnostic)** | Tỷ lệ trả = `sum(return_quantity) / sum(quantity_sold)` theo category+size. Kích thước có tỷ lệ rất cao (VD: XL/XXL trong thời trang) → vấn đề size guide hoặc chất lượng. |
| **Dự báo (Predictive)** | Danh mục tỷ lệ trả cao → doanh thu ròng thấp hơn → chi phí ẩn trong dự báo revenue. |
| **Đề xuất (Prescriptive)** | Danh mục tỷ lệ trả cao → cải thiện mô tả sản phẩm, thêm size guide, hoặc loại bỏ dòng sản phẩm. Chi phí trả hàng ước tính = `sum(refund_amount)` tất cả returns. |

**Ghi chú:** `category` và `size` đã có sẵn trong `fact_returns` từ giai đoạn xây mart — không cần re-merge với `products`.

**Cách xây dựng:**
```python
return_by_cat_size = fact_returns.groupby(['category','size'])['return_quantity'].sum()
items_by_cat_size = fact_items.groupby(['category','size'])['quantity'].sum()
return_rate = (return_by_cat_size / items_by_cat_size).unstack()
return_rate.plot(kind='bar', ax=ax, colormap='viridis')
```

---

### Biểu đồ 7 — Số Ngày Hết hàng vs. Tỷ lệ Lấp Đầy Hàng tháng (Đường hai trục y)

| Tiêu chí | Mô tả |
|---|---|
| **Mô tả (Descriptive)** | Đường hai trục y: trục y trái = số ngày hết hàng trung bình hàng tháng, trục y phải = fill rate. Cho thấy sức khỏe inventory theo thời gian. |
| **Chẩn đoán (Diagnostic)** | Mối quan hệ nghịch giữa stockout days và fill rate xác nhận tính hợp lệ của metric. Stockout days tăng ở các tháng sau → kế hoạch inventory không theo kịp tăng trưởng demand. |
| **Dự báo (Predictive)** | `prev_month_stockout_flag` và `prev_month_fill_rate` trễ 1 tháng là input features cho mô hình dự báo. |
| **Đề xuất (Prescriptive)** | Giai đoạn stockout cao → cải thiện lead time đặt hàng lại hoặc tăng safety stock. Fill rate thấp dai dẳng → đàm phán lại hợp đồng nhà cung cấp hoặc đa dạng hóa nguồn. |

**Nhãn cảnh báo:** *"PROXY — Ảnh chụp Hàng tháng"* — vì `inventory.csv` chỉ cung cấp ảnh chụp hàng tháng (không phải chi tiết ngày), biểu đồ này dùng trung bình hàng tháng. Biến đổi trong ngày trong tháng không nhìn thấy được.

**Cách xây dựng:**
```python
monthly_inv = fact_inv.set_index('date').resample('M').mean()
ax1.plot(monthly_inv.index, monthly_inv['stockout_days'], color='red')
ax2 = ax1.twinx()
ax2.plot(monthly_inv.index, monthly_inv['fill_rate'], color='blue')
```

---

### Biểu đồ 8 — Sessions vs. Số Đơn hàng Hàng ngày (Đường hai trục y)

| Tiêu chí | Mô tả |
|---|---|
| **Mô tả (Descriptive)** | Đường hai trục y: đường xanh lá = sessions hàng ngày, đường cam = số đơn hàng hàng ngày. Cho thấy khối lượng traffic và mối quan hệ với conversion. |
| **Chẩn đoán (Diagnostic)** | Traffic spike không đi kèm order spike → vấn đề conversion (UX xấu, giá, hoặc traffic chất lượng thấp). Traffic giảm dai dẳng → suy giảm SEO hoặc kênh marketing. |
| **Dự báo (Predictive)** | `total_sessions` là leading indicator — dùng làm feature trong mô hình dự báo (nhưng chỉ đến feature availability freeze date). |
| **Đề xuất (Prescriptive)** | Giai đoạn conversion thấp → audit checkout funnel, xem lại giá. Sessions giảm → đầu tư SEO, content marketing, hoặc paid acquisition. |

**Nhãn cảnh báo:** *"PROXY — Tổng hợp Ngày, Không phải cấp Session"* — vì `web_traffic.csv` tổng hợp đến daily totals (không phải per-session), biểu đồ này không tính được funnel conversion session-to-order thực sự.

**Cách xây dựng:**
```python
fact_wt_daily['date'] = pd.to_datetime(fact_wt_daily['date'])
merged = fact_wt_daily.merge(order_daily[['date','order_count']], on='date', how='left')
ax1.plot(merged['date'], merged['total_sessions'], color='green', alpha=0.7)
ax2.plot(merged['date'], merged['order_count'], color='orange', alpha=0.7)
```

---

### Biểu đồ 9 — Tỷ lệ Hủy theo Phương thức Thanh toán (Bar ngang)

| Tiêu chí | Mô tả |
|---|---|
| **Mô tả (Descriptive)** | Horizontal bar: trục y = phương thức thanh toán, trục x = tỷ lệ hủy (đơn hủy / tổng đơn). Xếp hạng phương thức theo mối liên hệ với hủy đơn. |
| **Chẩn đoán (Diagnostic)** | Phương thức có tỷ lệ hủy cao có thể chỉ vấn đề tin cậy (VD: cash-on-delivery không có recourse) hoặc ma sát trong luồng thanh toán. |
| **Dự báo (Predictive)** | Thay đổi mix phương thức thanh toán dùng làm leading indicator cho rủi ro hủy trong dự báo revenue. |
| **Đề xuất (Prescriptive)** | Phương thức tỷ lệ hủy cao → thêm tùy chọn trả góp, cải thiện payment gateway, hoặc đặt giới hạn đơn hàng. |

**Ghi chú:** Ngôn ngữ: *"các yếu tố liên quan đến hủy"* — vì `orders.csv` không có cột lý do hủy, không thể xác lập quan hệ nhân quả.

**Cách xây dựng:**
```python
total_by_method = fact_orders.groupby('payment_method').size()
cancelled_by_method = fact_orders[fact_orders['order_status']=='cancelled'].groupby('payment_method').size()
cancel_rate = (cancelled_by_method / total_by_method).sort_values(ascending=False)
cancel_rate.plot(kind='barh', ax=ax, color='coral')
```

---

## Sơ đồ Kiến trúc

```
Raw CSV files (dataset/)
    │
    ▼
src/preprocess.py          ← typed CSV loaders, date parsing
    │
    ▼
notebooks/01_data_audit    ← null checks, PK/FK, constraints, consistency
    │
    ▼
Analytical Marts (outputs/tables/)
  ├─ fact_orders.csv          [PK: order_id]
  ├─ fact_order_items.csv    [PK: order_item_id]
  ├─ fact_returns.csv        [PK: return_id]
  ├─ fact_daily_revenue.csv  [PK: date]
  ├─ fact_customer_behavior.csv  [PK: customer_id]
  ├─ fact_web_traffic_daily.csv  [PK: date]
  ├─ fact_web_traffic_by_source.csv  [PK: (date, traffic_source)]
  ├─ fact_inventory_monthly_shift.csv  [PK: date, shifted 1 month]
  └─ fact_daily_all.csv      [PK: date]
           │
           ▼
notebooks/04_eda           ← 9 biểu đồ (Descriptive/Diagnostic/Predictive/Prescriptive)
           │
           ▼
src/features.py            ← pipeline kỹ thuật đặc trưng
    ├─ add_calendar_features
    ├─ add_lag_features       (shift-1: không leakage)
    ├─ add_rolling_features   (shift-1: không leakage)
    ├─ add_fourier_features   (annual + weekly harmonics)
    ├─ add_yoy_growth
    ├─ add_vietnamese_holidays
    ├─ add_promo_features
    └─ add_inventory_features (1-month shifted: không leakage)
           │
           ▼
notebooks/05_forecasting
    │
    ├─ Baseline Models (SeasonalNaive, WeekdayAvg, CalendarRidge)
    │       │
    │       ▼
    │   time_cv_splits()     ← expanding-window CV
    │       │
    │       ▼
    │   recursive_cv()       ← autoregressive lag simulation
    │       │
    │       ▼
    │   CV results           ← model selection
    │
    ├─ LightGBM (n_estimators=2000, lr=0.05, early_stopping)
    │       │
    │       ▼
    │   shap.TreeExplainer   ← SHAP beeswarm + bar
    │
    └─ recursive_forecast()  ← tầm nhìn 548 ngày, chọn model
              │
              ▼
        submission.csv       ← validated against sample_submission.csv
```
