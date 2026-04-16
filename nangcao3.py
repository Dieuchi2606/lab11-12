import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from gui_helper import hien_thi_bang
from chart_helper import hien_bieu_do

df = pd.read_csv("time_series_data.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").set_index("Date")

df["Lag_1"] = df["Value"].shift(1)
df["MA_3"] = df["Value"].rolling(window=3).mean()
df["MA_7"] = df["Value"].rolling(window=7).mean()

data = df.dropna()

X = data[["Lag_1", "MA_3", "MA_7"]]
y = data["Value"]

split_index = int(len(data) * 0.8)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

result = pd.DataFrame({
    "Ngay": y_test.index,
    "ThucTe": y_test.values,
    "DuDoan": y_pred.round(2)
})

hien_thi_bang(result, "LAB 12 - NC3 - SO SANH THUC TE VA DU DOAN")

plt.figure(figsize=(10, 5))
plt.plot(y_test.index, y_test.values, label="Thuc te")
plt.plot(y_test.index, y_pred, label="Du doan")
plt.legend()
hien_bieu_do("So sanh gia tri thuc te va du doan")