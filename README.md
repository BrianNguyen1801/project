# Dự Đoán Năng Suất Làm Việc — Screen Time & Mental Wellness

Dự án phân tích dữ liệu và xây dựng mô hình **Linear Regression** dự đoán điểm năng suất làm việc hằng ngày (`productivity_0_100`) từ thời gian dùng màn hình, giấc ngủ và mức độ căng thẳng, kèm ứng dụng minh họa bằng **Streamlit**.

## 1. Research Questions
1. Thời gian sử dụng màn hình hằng ngày tương quan như thế nào với mức độ căng thẳng, chất lượng giấc ngủ và năng suất tổng thể?
2. Có sự khác biệt đáng kể nào về thời gian sử dụng màn hình, mức độ căng thẳng và năng suất giữa các nhóm nghề nghiệp (`occupation`) hoặc hình thức làm việc (`work_mode`) khác nhau không?
3. Các yếu tố chính như `screen_time_hours`, `sleep_hours` và `stress_level_0_10` có thể dự đoán tuyến tính điểm `productivity_0_100` chính xác đến mức nào?
4. Giữa thời gian dùng màn hình giải trí (`leisure_screen_hours`) và thời gian dùng màn hình làm việc (`work_screen_hours`), yếu tố nào cho thấy mối liên hệ tiêu cực mạnh hơn đối với năng suất?
5. Mô hình Linear Regression có dự đoán năng suất đồng đều trên các hình thức làm việc (`Remote`, `Hybrid`, `In-person`) không, hay có nhóm nào sai số lớn hơn?

> *Lưu ý:* Dự án phân tích trên dữ liệu khảo sát hiện có; các kết luận phản ánh mối liên hệ tương quan trong tập dữ liệu quan sát, không chứng minh quan hệ nhân quả.

## 2. Nguồn dữ liệu
- **Tập dữ liệu chính:** `ScreenTime vs MentalWellness.csv` gồm **400 bản ghi** người dùng, 16 cột ban đầu.
- **Thời gian & Phạm vi:** Dữ liệu được thu thập vào năm **2025**, không giới hạn khu vực (`region: None`).
- **Phân bố `work_mode`:** `Remote` (150), `Hybrid` (146), `In-person` (104).
- **Làm sạch dữ liệu:** Loại bỏ cột định danh `user_id` và cột rỗng `Unnamed: 15`. Sau khi làm sạch, dữ liệu còn 400 dòng đầy đủ, không có giá trị thiếu.

## 3. Phương pháp
- **EDA:** Heatmap tương quan các biến số, bar chart so sánh theo `occupation`, và scatter plot đối chiếu từng yếu tố với `productivity_0_100`.
- **Feature set:** `screen_time_hours`, `sleep_hours`, `stress_level_0_10` (ma trận đầu vào 2D kích thước `(320, 3)` cho tập train và `(80, 3)` cho tập test).
- **Target:** `productivity_0_100` (thang điểm 0–100).
- **Train/Test split:** Chia 80/20 (`train_test_split`, `test_size=0.2`, `random_state=42`).
- **Model:** `LinearRegression` đa biến (Scikit-learn).
- **Đánh giá & Kiểm chứng:** `R²`, `MAE`, `MSE`/`RMSE` trên tập train và test, biểu đồ Actual vs Predicted, biểu đồ Residuals và kiểm tra `MAE` theo từng `work_mode`.

## 4. Key Findings

### Phân bố & Mối quan hệ quan sát được (EDA)
- **Theo nghề nghiệp (`occupation`):** Nhóm `Student` có tổng thời gian dùng màn hình cao nhất, mức độ căng thẳng cao nhất và chỉ số sức khỏe tinh thần thấp nhất (theo sát là `Employed`). Ngược lại, `Retired` và `Unemployed` dùng màn hình ít hơn rõ rệt, ít căng thẳng hơn và có điểm sức khỏe tinh thần cao hơn (nhưng độ phân tán lớn).
- **Thói quen màn hình & giấc ngủ:** Thời lượng ngủ giữa các nhóm gần như tương đồng; ở mọi nhóm, `leisure_screen_hours` luôn cao hơn nhiều so với `work_screen_hours`.
- **Tương quan với năng suất (`productivity_0_100`):** `stress_level_0_10` (`r = -0.88`), `screen_time_hours` (`r = -0.71`) và `leisure_screen_hours` (`r = -0.50`) càng cao thì năng suất càng giảm; trong khi `mental_wellness_index_0_100` (`r = 0.90`) và `sleep_hours` (`r = 0.52`) càng cao thì năng suất càng tăng. `work_screen_hours` (`r = -0.34`) không cho thấy quan hệ tuyến tính rõ ràng.

### Kết quả mô hình (Train vs Test)
| Tập dữ liệu | Số mẫu | R² | MAE | MSE | RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Train | 320 | 0.809 | 5.35 | - | - |
| Test | 80 | 0.761 | 5.48 | 45.21 | 6.72 |

- Chỉ số `R²` (`0.809` vs `0.761`) và `MAE` (`5.35` vs `5.48`) giữa tập train và test rất gần nhau, cho thấy mô hình **không bị overfitting** và giữ được độ ổn định tốt trên dữ liệu mới.

### Sai số theo `work_mode` (Generalization Check trên tập Test)
| Work Mode | Tổng số mẫu (toàn dataset) | Test MAE |
| :--- | :---: | :---: |
| `In-person` | 104 | 3.62 |
| `Remote` | 150 | 6.06 |
| `Hybrid` | 146 | 6.25 |

- Mô hình dự đoán chính xác nhất trên nhóm `In-person` (`MAE = 3.62`), trong khi nhóm `Remote` (`6.06`) và `Hybrid` (`6.25`) có sai số cao hơn.

## 5. Visualization Strategy

| Biểu đồ | Mục đích trả lời câu hỏi nghiên cứu | Ghi chú |
| :--- | :--- | :--- |
| Correlation Heatmap | Yếu tố nào liên hệ mạnh nhất với `productivity_0_100`? | Chỉ tính cho các biến số |
| Bar chart theo `occupation` | Thời gian màn hình, stress, giấc ngủ khác nhau thế nào giữa các nghề nghiệp? | Kèm giá trị trung bình và error bar |
| Scatter plot (`X` vs `productivity_0_100`) | Quan hệ giữa từng yếu tố và năng suất có dạng tuyến tính không? | Kiểm tra 6 biến trước khi chọn features cho model |
| Actual vs Predicted | Mô hình dự đoán sát giá trị thực tế đến mức nào? | Đối chiếu với đường lý tưởng `y = x` |
| Residual Plot | Sai số có phân bố ngẫu nhiên quanh 0 không? | Dùng `plt.axhline(0)` để kiểm tra độ lệch hệ thống |

## 6. Nghiên cứu bổ trợ (Supporting Research)
- **High Screen Time → Higher Stress:** Phát hiện mối tương quan thuận mạnh mẽ giữa thời gian sử dụng màn hình trung bình hằng ngày và mức độ căng thẳng cá nhân, dẫn đến mất tập trung và chán nản trong công việc; tăng thời gian dùng màn hình cũng liên quan đến suy giảm sức khỏe tâm lý và rối loạn nhịp sinh học giấc ngủ ([ResearchGate](https://www.researchgate.net/publication/372420120_AN_OBSERVATIONAL_PILOT_STUDY_ON_CORRELATION_BETWEEN_SCREEN_TIME_AND_STRESS_LEVEL)).
- **Screen Time → Lower Productivity:** Nghiên cứu trên các giảng viên đại học cho thấy thời gian sử dụng màn hình trên 5 giờ mỗi ngày và chứng nghiện màn hình đều ảnh hưởng tiêu cực đến khả năng làm việc và hiệu suất công việc ([Researcher.life](https://artefacts-discovery.researcher.life/full_text/DA-2/6c/6ca3b2c903403a64a6e73bfdc538ffdb/full_text/1c7f9d87ebda757a770e2ba4e0a2b101.pdf)).
- **Sleep Duration & Quality → Higher Productivity:** Chất lượng giấc ngủ kém gây ra mệt mỏi tinh thần, suy giảm sự tỉnh táo, trí nhớ và chức năng điều hành, tương quan với hiệu suất công việc thấp hơn và gia tăng tai nạn lao động ([PMC9911531](https://pmc.ncbi.nlm.nih.gov/articles/PMC9911531/)).
- **Mental Wellness → Higher Productivity:** Tổng quan nghiên cứu cho thấy lo âu và trầm cảm liên tục gây tổn thất năng suất thông qua tình trạng vắng mặt và làm việc kém hiệu quả, trong khi cải thiện các triệu chứng sức khỏe tinh thần mang lại sự gia tăng đáng kể về hiệu suất công việc ([PMC9663290](https://pmc.ncbi.nlm.nih.gov/articles/PMC9663290/)).

## 7. Hạn chế
- **Phạm vi biến đầu vào:** Mô hình chỉ sử dụng 3 biến (`screen_time_hours`, `sleep_hours`, `stress_level_0_10`), chưa đưa `work_mode`, `occupation` hoặc `sleep_quality_1_5` vào trực tiếp (dù sai số giữa các `work_mode` có sự chênh lệch).
- **Tính tuyến tính:** `LinearRegression` giả định quan hệ tuyến tính giữa các biến, có thể bỏ sót các ngưỡng phi tuyến.
- **Kích thước dữ liệu:** Tập dữ liệu có 400 bản ghi tự báo cáo, cần thận trọng khi suy rộng ra ngoài nhóm người dùng khảo sát.
- **Diễn giải:** Tương quan cao giữa các biến không đồng nghĩa với quan hệ nhân quả.

## 8. Hướng dẫn chạy project
Chạy trực tiếp trong 1 dòng lệnh từ thư mục gốc dự án:
```bash
pip install -r requirements.txt && streamlit run app.py