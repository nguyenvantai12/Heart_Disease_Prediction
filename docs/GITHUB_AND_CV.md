# Đưa dự án lên GitHub và ghi vào CV

## Chạy thử trên máy

Mở PowerShell trong `D:\Heart_Disease_Prediction`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Mở `http://localhost:8501`. Chụp màn hình giao diện và lưu thành `docs/demo.png` nếu muốn bổ sung hình demo vào README.

## Tạo repository

1. Đăng nhập GitHub, tạo repository tên `Heart_Disease_Prediction`.
2. Nếu đẩy bằng lệnh bên dưới, để repository mới trống: không tạo sẵn README, .gitignore hoặc license.
3. Thay `YOUR_USERNAME` trong URL bằng tên tài khoản thật rồi chạy:

```powershell
git init
git add .
git status
git diff --cached --stat
git commit -m "Hoàn thiện dự án phân tích và dự đoán bệnh tim"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Heart_Disease_Prediction.git
git push -u origin main
```

`.gitignore` loại môi trường `.venv`, file bí mật, cache và thư mục runtime của công cụ ra khỏi commit. Kiểm tra danh sách staged trước khi commit. Nếu Git chưa có thông tin tác giả, cấu hình tên và email của chính bạn bằng `git config user.name` và `git config user.email` trong repository rồi commit lại.

Mã ngrok cũ đã được bỏ khỏi notebook. Nếu token từng dùng còn hiệu lực, thu hồi token đó trong tài khoản ngrok. Xóa khỏi file không vô hiệu hóa token đã lộ.

Dữ liệu `heart.csv` được tác giả xác nhận tải từ nguồn hợp lệ. README đã ghi nhận xác nhận này.

GitHub chỉ lưu mã nguồn; việc đẩy repository không tự tạo website Streamlit đang hoạt động. Dùng link repository cho CV khi chưa có bản triển khai công khai.

## Mô tả repository gợi ý

Phân tích và dự đoán bệnh tim: khám phá dữ liệu, so sánh 12 cấu hình học máy và xây dựng giao diện Streamlit.

Chủ đề gợi ý: `python`, `machine-learning`, `scikit-learn`, `streamlit`, `data-analysis`, `classification`.

## Nội dung CV

**Phân tích và dự đoán bệnh tim | Python, pandas, scikit-learn, Streamlit**

- Phân tích 918 bản ghi; so sánh 4 thuật toán phân loại qua 3 phương pháp xử lý đặc trưng với cách chia tập huấn luyện/kiểm tra giữ tỷ lệ các lớp.
- Xây dựng quy trình tiền xử lý chỉ học trên tập huấn luyện; lưu mô hình và báo cáo các chỉ số Accuracy, Precision, Recall, F1, ROC-AUC có thể tái lập.
- Phát triển giao diện Streamlit và kiểm thử tính nhất quán giữa mô hình, số liệu đánh giá và giao diện dự đoán.

Nếu bổ sung điểm số, dùng đúng dòng mô hình/phương pháp trong README và ghi rõ đó là kết quả trên một tập kiểm tra được giữ riêng. Không mô tả là độ chính xác chẩn đoán thực tế hoặc kết quả kiểm định chéo.

Ví dụ đã đo trong phiên bản này: **KNN + RFE đạt độ chính xác 89,67% trên 184 mẫu kiểm tra, chia tập theo tỷ lệ 80/20 có giữ tỷ lệ các lớp, random_state=42.** Mô hình KNN được xuất cho giao diện dùng PCA nên có điểm khác; không gán điểm RFE cho bản PCA.
