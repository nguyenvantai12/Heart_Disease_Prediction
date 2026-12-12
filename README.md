# Phân tích và dự đoán bệnh tim bằng học máy

Dự án cá nhân của **Nguyễn Văn Tài**, thực hiện phân tích dữ liệu khám phá (EDA), so sánh bốn thuật toán phân loại qua ba phương pháp xử lý đặc trưng và xây dựng giao diện dự đoán bằng Streamlit.

**Công nghệ sử dụng:** Python · pandas · NumPy · scikit-learn · matplotlib · seaborn · Streamlit

Bài toán dự đoán nhãn nhị phân `HeartDisease` trong bộ dữ liệu. Kết quả phục vụ học tập và minh họa kỹ thuật học máy, chưa được kiểm định để chẩn đoán hoặc dự báo nguy cơ mắc bệnh trong tương lai.

## Nội dung thực hiện

- Khám phá 918 bản ghi với 11 đặc trưng đầu vào và một nhãn mục tiêu.
- So sánh K láng giềng gần nhất (KNN), Cây quyết định, Naive Bayes và Hồi quy logistic.
- Thực hiện 12 cấu hình: bốn thuật toán kết hợp với chọn đặc trưng theo tương quan, loại bỏ đặc trưng đệ quy (RFE) và phân tích thành phần chính (PCA).
- Chia dữ liệu trước khi học các bước mã hóa, chuẩn hóa, chọn đặc trưng và PCA để tránh rò rỉ dữ liệu từ tập kiểm tra.
- Lưu mô hình, bộ tiền xử lý và báo cáo đánh giá để có thể chạy lại thí nghiệm.
- Xây dựng giao diện nhập đặc trưng và hiển thị dự đoán cùng kết quả đánh giá của đúng mô hình đang sử dụng.

## Cài đặt và chạy ứng dụng

Sử dụng **Python 3.13**, phiên bản đã dùng để kiểm tra dự án. Mở PowerShell tại thư mục gốc và chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Truy cập <http://localhost:8501>. Các mô hình đã huấn luyện được lưu sẵn nên có thể mở ứng dụng ngay sau khi cài thư viện. Gọi trực tiếp Python trong `.venv` giúp không phải thay đổi chính sách kích hoạt môi trường của PowerShell.

Trên macOS hoặc Linux:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## Huấn luyện lại và kiểm thử

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`train.py` chạy lại 12 cấu hình, ghi đè bảy tệp mô hình/tiền xử lý và hai báo cáo đánh giá trong `Data/`. Dữ liệu được chia theo tỷ lệ **80% huấn luyện, 20% kiểm tra**, giữ tỷ lệ các lớp bằng `stratify`, với `random_state=42`. Mỗi cấu hình dùng một mô hình riêng. Bốn mô hình xuất cho giao diện sử dụng **PCA** và chỉ được huấn luyện trên tập huấn luyện.

Để mở notebook:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m jupyter lab
```

Mở `final.ipynb` từ thư mục gốc để xem EDA và các thí nghiệm. `Demo.ipynb` hướng dẫn khởi chạy ứng dụng. Các notebook chạy trên máy, không cần Colab, Google Drive hay ngrok.

Sau khi cài thư viện phát triển, có thể chạy lại toàn bộ notebook và cập nhật bảng kết quả, biểu đồ bằng:

```powershell
.\.venv\Scripts\python.exe scripts/check_notebooks.py
.\.venv\Scripts\python.exe scripts/build_report.py
```

## Kết quả đánh giá

<!-- RESULTS_START -->
**Tập huấn luyện: 734 mẫu · Tập kiểm tra: 184 mẫu · random_state=42.**

Kết quả trên tập kiểm tra của các mô hình PCA được xuất cho ứng dụng:

| Mô hình | Độ chính xác (Accuracy) | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| K láng giềng gần nhất (KNN) | 83,70% | 86,73% | 83,33% | 0,850 | 0,895 |
| Cây quyết định | 77,17% | 83,33% | 73,53% | 0,781 | 0,786 |
| Naive Bayes | 86,96% | 88,24% | 88,24% | 0,882 | 0,901 |
| Hồi quy logistic | 84,78% | 84,91% | 88,24% | 0,865 | 0,884 |

PCA giữ lại **6 thành phần**, giải thích **86,10%** phương sai trên tập huấn luyện.

![So sánh độ chính xác trên tập kiểm tra của 12 cấu hình](docs/model_comparison.png)

Kết quả đầy đủ: [Bảng CSV](Data/model_comparison.csv) · [Báo cáo JSON kèm ma trận nhầm lẫn](Data/metrics.json).
<!-- RESULTS_END -->

Các chỉ số Precision, Recall và F1 được tính cho lớp dương (`HeartDisease=1`). ROC-AUC sử dụng điểm xác suất của lớp 1. Ma trận nhầm lẫn trong `metrics.json` có hàng là nhãn thực tế, cột là nhãn dự đoán, theo thứ tự lớp `[0, 1]`.

Ứng dụng hiển thị **độ chính xác trên tập kiểm tra của mô hình PCA đang dùng**. Tệp `accuracies.pkl` lưu độ chính xác trung bình của ba phương pháp để so sánh, không đại diện cho một mô hình triển khai riêng lẻ.

Trong 12 cấu hình đã thử, **KNN kết hợp RFE đạt độ chính xác cao nhất: 89,67% trên 184 mẫu kiểm tra** của lần chia này. Đây là kết quả khám phá trên một tập kiểm tra cố định. Để lựa chọn mô hình cuối cùng, cần sử dụng tập xác thực hoặc kiểm định chéo và dành riêng một tập kiểm tra cuối chưa tham gia lựa chọn.

## Dữ liệu

- Tệp `Data/heart.csv` gồm **918 bản ghi, 11 đặc trưng và nhãn HeartDisease**. Theo xác nhận của tác giả dự án, dữ liệu được tải từ nguồn hợp lệ.
- Đặc trưng phân loại: `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, `ST_Slope`.
- Đặc trưng số: `Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`. `FastingBS` là biến nhị phân.
- `HeartDisease=0`: không có bệnh tim theo nhãn dữ liệu; `HeartDisease=1`: có bệnh tim theo nhãn dữ liệu.

## Hạn chế và hướng phát triển

- Dữ liệu không có giá trị rỗng, nhưng một số giá trị cholesterol và huyết áp bằng 0 cần được xem xét thêm. Phiên bản hiện tại giữ nguyên các bản ghi khi huấn luyện.
- Mã hóa nhãn gán thứ tự số cho các nhóm phân loại. Thứ tự này có thể ảnh hưởng đến tương quan, mô hình tuyến tính và PCA. Có thể thử mã hóa one-hot để so sánh.
- Kết quả hiện tại dựa trên một lần chia tập huấn luyện/kiểm tra; chưa thực hiện kiểm định chéo, đánh giá trên dữ liệu độc lập, hiệu chỉnh xác suất hoặc đánh giá theo nhóm bệnh nhân.
- Các mối liên hệ trong EDA không chứng minh quan hệ nhân quả. Dự đoán nhãn và điểm xác suất của mô hình không thay thế chẩn đoán y khoa hoặc bảo đảm một người không mắc bệnh.
- Các tệp Joblib cần được nạp với phiên bản scikit-learn đã cố định trong `requirements.txt`; chỉ nạp tệp từ nguồn tin cậy.

## Cấu trúc dự án

```text
Heart_Disease_Prediction/
├── app.py                      # Giao diện Streamlit
├── heart_model.py              # Tiền xử lý và dự đoán dùng chung
├── train.py                    # Huấn luyện và so sánh 12 cấu hình
├── final.ipynb                 # Phân tích dữ liệu và so sánh mô hình
├── Demo.ipynb                  # Hướng dẫn chạy ứng dụng
├── Data/
│   ├── heart.csv               # Dữ liệu đầu vào
│   ├── *.pkl                   # Bảy tệp mô hình và tiền xử lý
│   ├── metrics.json            # Chỉ số, cách chia tập, phiên bản, mã băm
│   └── model_comparison.csv    # Bảng so sánh 12 cấu hình
├── docs/                       # Biểu đồ, hướng dẫn GitHub và nội dung CV
├── scripts/                    # Chạy notebook và tạo báo cáo
├── tests/test_project.py       # Kiểm thử tiền xử lý, mô hình và giao diện
├── requirements.txt
├── requirements-dev.txt
└── .github/workflows/ci.yml     # Kiểm thử tự động trên GitHub
```

GitHub Actions tự động kiểm tra việc tách biệt dữ liệu huấn luyện/kiểm tra, tính nhất quán của kết quả mô hình và thao tác dự đoán trên giao diện khi có lần đẩy mã hoặc yêu cầu hợp nhất.

Xem [hướng dẫn đưa lên GitHub và nội dung CV tiếng Việt](docs/GITHUB_AND_CV.md).
