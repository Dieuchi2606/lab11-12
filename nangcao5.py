import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

X = df[["X1", "X2", "X"]]
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Chưa chuẩn hóa
model_raw = LogisticRegression(max_iter=1000)
model_raw.fit(X_train, y_train)
pred_raw = model_raw.predict(X_test)
acc_raw = accuracy_score(y_test, pred_raw)

# Có chuẩn hóa
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_scaled = LogisticRegression(max_iter=1000)
model_scaled.fit(X_train_scaled, y_train)
pred_scaled = model_scaled.predict(X_test_scaled)
acc_scaled = accuracy_score(y_test, pred_scaled)

result = pd.DataFrame({
    "TrangThai": ["Chua chuan hoa", "Sau chuan hoa"],
    "Accuracy": [round(acc_raw, 4), round(acc_scaled, 4)]
})

ghi_chu = """NC5:
- So sánh Logistic Regression trước và sau chuẩn hóa dữ liệu
- Dùng StandardScaler
- Accuracy cao hơn cho thấy chuẩn hóa có lợi hơn trong bài toán này
"""

hien_thi_bang(result, "NC5 - SO SANH TRUOC VA SAU CHUAN HOA", ghi_chu)