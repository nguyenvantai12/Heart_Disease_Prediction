"""Local Streamlit demonstration of the exported PCA classifiers."""
import json

import pandas as pd
import streamlit as st

from heart_model import DATA_DIR, load_artifacts, transform_inputs

st.set_page_config(page_title="Phân tích và dự đoán bệnh tim", page_icon="🫀", layout="wide")


@st.cache_resource
def load_project():
    artifacts = load_artifacts()
    metrics = json.loads((DATA_DIR / "metrics.json").read_text(encoding="utf-8"))
    return artifacts, metrics


try:
    artifacts, metrics = load_project()
except (FileNotFoundError, ValueError, ImportError) as exc:
    st.error(f"Không thể nạp mô hình: {exc}. Hãy cài requirements.txt và chạy python train.py.")
    st.stop()

st.title("🫀 Phân loại bệnh tim bằng học máy")
st.write("Khám phá dự đoán của 4 mô hình từ 11 đặc trưng trong bộ dữ liệu HeartDisease.")
st.info("Demo học thuật cho portfolio. Kết quả phân loại và điểm xác suất của mô hình "
        "không phải chẩn đoán hay xác suất mắc bệnh đã được kiểm định lâm sàng.")

with st.sidebar:
    st.header("Mô hình")
    names = list(artifacts["trained_models"])
    choice = st.selectbox("Chọn mô hình", names, index=names.index("Logistic Regression"))
    result = next(r for r in metrics["results"] if r["model"] == choice and r["method"] == "PCA")
    st.caption("Kết quả tập test của đúng mô hình PCA đang dùng")
    st.metric("Độ chính xác (Accuracy)", f"{result['accuracy']:.2%}")
    st.metric("Độ nhạy (Recall) · lớp 1", f"{result['recall']:.2%}")
    st.metric("F1 · lớp 1", f"{result['f1']:.3f}")
    st.caption(f"Huấn luyện: {metrics['train_rows']} mẫu · Kiểm tra: {metrics['test_rows']} mẫu. "
               f"Chia tập giữ tỷ lệ các lớp, random_state={metrics['random_state']}.")
    st.caption(f"PCA: {metrics['pca_components']} thành phần, "
               f"giữ {metrics['pca_explained_variance']:.1%} phương sai trên tập train.")

def category(label, column):
    return st.selectbox(label, artifacts["le_dict"][column].classes_.tolist())


with st.form("prediction"):
    st.subheader("Nhập đặc trưng")
    left, right = st.columns(2)
    with left:
        age = st.number_input("Tuổi (Age)", min_value=20, max_value=100, value=50)
        sex = category("Giới tính (F / M)", "Sex")
        chest = category("Loại đau ngực (ChestPainType)", "ChestPainType")
        bp = st.number_input("Huyết áp lúc nghỉ (mmHg)", min_value=0, max_value=250, value=130)
        cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=0, max_value=650, value=200)
        fasting = st.selectbox("Đường huyết lúc đói >120 mg/dL (0: Không, 1: Có)", [0, 1])
    with right:
        ecg = category("ECG lúc nghỉ (RestingECG)", "RestingECG")
        max_hr = st.number_input("Nhịp tim tối đa (bpm)", min_value=40, max_value=220, value=150)
        angina = category("Đau ngực khi gắng sức (N / Y)", "ExerciseAngina")
        oldpeak = st.number_input("ST depression (Oldpeak)", min_value=-3.0, max_value=7.0, value=0.0, step=0.1)
        slope = category("Độ dốc đoạn ST (ST_Slope)", "ST_Slope")
    submitted = st.form_submit_button("Dự đoán", width="stretch")

if submitted:
    frame = pd.DataFrame([{
        "Age": age, "Sex": sex, "ChestPainType": chest, "RestingBP": bp,
        "Cholesterol": cholesterol, "FastingBS": fasting, "RestingECG": ecg,
        "MaxHR": max_hr, "ExerciseAngina": angina, "Oldpeak": oldpeak, "ST_Slope": slope,
    }])
    transformed = transform_inputs(frame, artifacts)
    model = artifacts["trained_models"][choice]
    prediction = int(model.predict(transformed)[0])
    class_one = list(model.classes_).index(1)
    score = float(model.predict_proba(transformed)[0, class_one])
    st.subheader(f"Dự đoán: HeartDisease = {prediction}")
    st.write("Lớp 1: có bệnh tim theo nhãn dữ liệu." if prediction else "Lớp 0: không có bệnh tim theo nhãn dữ liệu.")
    st.metric("Điểm xác suất lớp 1 của mô hình", f"{score:.1%}")
    st.caption("Điểm predict_proba chưa được hiệu chỉnh xác suất. Không diễn giải lớp 0 là bảo đảm không mắc bệnh.")

with st.expander("So sánh các thí nghiệm"):
    st.caption("12 cấu hình trên cùng một tập kiểm tra được giữ riêng. Chưa thực hiện kiểm định chéo.")
    comparison = pd.DataFrame(metrics["results"]).drop(columns="confusion_matrix")
    comparison["model"] = comparison["model"].replace({
        "K-Nearest Neighbors (KNN)": "K láng giềng gần nhất (KNN)",
        "Decision Tree": "Cây quyết định", "Logistic Regression": "Hồi quy logistic",
    })
    comparison["method"] = comparison["method"].replace({"Correlation": "Chọn theo tương quan"})
    comparison = comparison.rename(columns={
        "model": "Mô hình", "method": "Phương pháp", "accuracy": "Độ chính xác (Accuracy)",
        "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC",
    })
    st.dataframe(comparison, hide_index=True, width="stretch")
    st.caption("Accuracy trung bình của ba phương pháp trong accuracies.pkl là thống kê so sánh, "
               "không phải accuracy của một mô hình triển khai.")

st.caption("Nguyễn Văn Tài · Python, pandas, scikit-learn & Streamlit")
