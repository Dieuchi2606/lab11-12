import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

# 1. Khao sat nhanh
summary = pd.DataFrame({
    "Cot": df.columns,
    "KieuDuLieu": df.dtypes.astype(str).values,
    "SoGiaTriThieu": df.isna().sum().values
})

hien_thi_bang(
    summary,
    "NC7 - KHAO SAT DU LIEU",
    "Du lieu da duoc doc va khao sat nhanh truoc khi truc quan hoa va mo hinh hoa."
)

# 2. Trực quan hóa 4 biểu đồ

# Biểu đồ cột
group_data = df.groupby("Nhom", as_index=False)["GiaTri"].mean()
plt.figure(figsize=(8, 5))
plt.bar(group_data["Nhom"], group_data["GiaTri"])
plt.title("Bieu do cot - Gia tri trung binh theo nhom")
plt.xlabel("Nhom")
plt.ylabel("GiaTri trung binh")
plt.tight_layout()
plt.show()

# Histogram
plt.figure(figsize=(8, 5))
plt.hist(df["GiaTri"], bins=10)
plt.title("Histogram - Phan phoi GiaTri")
plt.xlabel("GiaTri")
plt.ylabel("Tan suat")
plt.tight_layout()
plt.show()

# Boxplot
plt.figure(figsize=(8, 5))
plt.boxplot(df["GiaTri"])
plt.title("Boxplot - Kiem tra ngoai le")
plt.tight_layout()
plt.show()

# Scatter
plt.figure(figsize=(8, 5))
plt.scatter(df["X"], df["Y"])
plt.title("Scatter plot - Moi quan he giua X va Y")
plt.xlabel("X")
plt.ylabel("Y")
plt.tight_layout()
plt.show()

# 3. Mo hinh Linear Regression
X = df[["X"]]
y = df["Y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

result = pd.DataFrame({
    "X_Test": X_test["X"].values,
    "ThucTe": y_test.values,
    "DuDoan": y_pred.round(2)
}).sort_values("X_Test")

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
    "NC7 - KET QUA DU DOAN",
    "So sanh gia tri thuc te va gia tri du doan cua mo hinh."
)

hien_thi_bang(
    metric,
    "NC7 - CHI SO DANH GIA MO HINH",
    "MSE va R2 duoc dung de danh gia do phu hop cua mo hinh."
)

# 4. Biểu đồ thực tế và dự đoán
plt.figure(figsize=(9, 5))
plt.scatter(result["X_Test"], result["ThucTe"], label="Thuc te")
plt.plot(result["X_Test"], result["DuDoan"], label="Du doan")
plt.title("So sanh gia tri thuc te va gia tri du doan")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.tight_layout()
plt.show()

# 5. Kết luận ngắn
ket_luan = pd.DataFrame({
    "NoiDung": [
        "Du lieu co the doc va phan tich de dang",
        "Bieu do cot cho thay su khac biet giua cac nhom",
        "Histogram mo ta phan phoi cua GiaTri",
        "Scatter cho thay X va Y co quan he tuyen tinh tuong doi",
        "Mo hinh hoi quy tuyen tinh du doan duoc Y tu X",
        "Can xem MSE va R2 de danh gia chat luong mo hinh"
    ]
})

hien_thi_bang(
    ket_luan,
    "NC7 - KET LUAN MINI PROJECT",
    "Day la phan tong hop nhan xet ngan gon theo yeu cau bai mini project."
)