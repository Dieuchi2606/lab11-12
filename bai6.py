import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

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
    "GiaTriThuc": y_test.values,
    "DuDoan": y_pred.round(2)
}).sort_values("X_Test")

metric = pd.DataFrame({
    "ChiSo": ["MSE", "HeSo", "Intercept"],
    "GiaTri": [
        round(mean_squared_error(y_test, y_pred), 4),
        round(model.coef_[0], 4),
        round(model.intercept_, 4)
    ]
})

hien_thi_bang(
    result,
    "BAI 6 - KET QUA DU DOAN HOI QUY TUYEN TINH",
    "Bang nay so sanh gia tri thuc te va du doan."
)

hien_thi_bang(
    metric,
    "BAI 6 - CHI SO MO HINH",
    "MSE cang nho thi mo hinh cang tot. He so va intercept the hien phuong trinh hoi quy."
)

plt.figure(figsize=(9, 5))
plt.scatter(result["X_Test"], result["GiaTriThuc"], label="Thuc te")
plt.plot(result["X_Test"], result["DuDoan"], label="Du doan")
plt.title("Hoi quy tuyen tinh - Thuc te va du doan")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.tight_layout()
plt.show()