import pandas as pd
from sklearn.linear_model import LinearRegression
from gui_helper import hien_thi_bang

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

last_lag = data["Value"].iloc[-1]
future_preds = []

for i in range(5):
    pred = model.predict([[last_lag, last_lag, last_lag]])[0]
    future_preds.append(pred)
    last_lag = pred

result = pd.DataFrame({
    "Buoc": [1, 2, 3, 4, 5],
    "DuBao": [round(x, 2) for x in future_preds]
})

hien_thi_bang(result, "LAB 12 - NC2 - DU BAO 5 BUOC TIEP THEO")