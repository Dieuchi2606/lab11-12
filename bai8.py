import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from gui_helper import hien_thi_bang

# Đọc dữ liệu
df = pd.read_csv("data.csv")

# =========================
# 1. Khám phá dữ liệu
# =========================
summary = pd.DataFrame({
    "Cot": df.columns,
    "KieuDuLieu": df.dtypes.astype(str).values,
    "SoGiaTriThieu": df.isna().sum().values
})

describe_df = df.describe().reset_index()

hien_thi_bang(
    df.head(),
    "BAI 8 - 5 DONG DAU DU LIEU",
    "Da doc file data.csv va hien thi 5 dong dau."
)

hien_thi_bang(
    summary,
    "BAI 8 - THONG TIN DU LIEU",
    "Bang nay cho biet kieu du lieu va so gia tri thieu tung cot."
)

hien_thi_bang(
    describe_df,
    "BAI 8 - THONG KE MO TA CAC COT SO",
    "Thong ke mo ta du lieu truoc khi truc quan hoa va mo hinh hoa."
)

# =========================
# 2. Biểu đồ 1: Biểu đồ cột
# =========================
group_data = df.groupby("Nhom", as_index=False)["GiaTri"].mean()
group_data.columns = ["Nhom", "GiaTriTrungBinh"]

plt.figure(figsize=(8, 5))
plt.bar(group_data["Nhom"], group_data["GiaTriTrungBinh"])
plt.title("Bieu do cot - Gia tri trung binh theo nhom")
plt.xlabel("Nhom")
plt.ylabel("Gia tri trung binh")
plt.tight_layout()
plt.show()

# =========================
# 3. Biểu đồ 2: Histogram
# =========================
plt.figure(figsize=(8, 5))
plt.hist(df["GiaTri"], bins=10)
plt.title("Histogram - Phan phoi GiaTri")
plt.xlabel("GiaTri")
plt.ylabel("Tan suat")
plt.tight_layout()
plt.show()

# =========================
# 4. Biểu đồ 3: Scatter plot
# =========================
plt.figure(figsize=(8, 5))
plt.scatter(df["X"], df["Y"])
plt.title("Scatter plot - Moi quan he giua X va Y")
plt.xlabel("X")
plt.ylabel("Y")
plt.tight_layout()
plt.show()

# =========================
# 5. Mô hình Linear Regression
# =========================
X = df[["X"]]
y = df["Y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Bảng kết quả dự đoán
result = pd.DataFrame({
    "X_Test": X_test["X"].values,
    "GiaTriThuc": y_test.values,
    "DuDoan": y_pred.round(2)
}).sort_values("X_Test")

# Bảng chỉ số mô hình
metric = pd.DataFrame({
    "ChiSo": ["MSE", "R2", "HeSo", "Intercept"],
    "GiaTri": [
        round(mean_squared_error(y_test, y_pred), 4),
        round(r2_score(y_test, y_pred), 4),
        round(model.coef_[0], 4),
        round(model.intercept_, 4)
    ]
})

hien_thi_bang(
    result,
    "BAI 8 - KET QUA DU DOAN MO HINH",
    "Bang nay so sanh gia tri thuc te va gia tri du doan cua mo hinh Linear Regression."
)

hien_thi_bang(
    metric,
    "BAI 8 - CHI SO DANH GIA MO HINH",
    "MSE cang nho va R2 cang cao thi mo hinh cang phu hop."
)

# =========================
# 6. Biểu đồ thực tế và dự đoán
# =========================
plt.figure(figsize=(9, 5))
plt.scatter(result["X_Test"], result["GiaTriThuc"], label="Thuc te")
plt.plot(result["X_Test"], result["DuDoan"], label="Du doan")
plt.title("So sanh gia tri thuc te va du doan")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.tight_layout()
plt.show()