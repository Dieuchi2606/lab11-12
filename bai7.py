import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

X = df[["X1", "X2"]]
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

result = pd.DataFrame({
    "X1": X_test["X1"].values,
    "X2": X_test["X2"].values,
    "Y_ThucTe": y_test.values,
    "Y_DuDoan": y_pred
})

metric = pd.DataFrame({
    "ChiSo": ["Accuracy"],
    "GiaTri": [round(accuracy_score(y_test, y_pred), 4)]
})

hien_thi_bang(
    result,
    "BAI 7 - KET QUA PHAN LOAI",
    "So sanh nhan thuc te va nhan du doan cua mo hinh Logistic Regression."
)

hien_thi_bang(
    metric,
    "BAI 7 - DO CHINH XAC MO HINH",
    "Accuracy cang cao thi mo hinh phan loai cang tot."
)

plt.figure(figsize=(8, 5))
plt.scatter(result["X1"], result["X2"], c=result["Y_DuDoan"])
plt.title("Phan loai don gian - Mau theo nhan du doan")
plt.xlabel("X1")
plt.ylabel("X2")
plt.tight_layout()
plt.show()