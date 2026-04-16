import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from gui_helper import hien_thi_bang

df = pd.read_csv("time_series_data.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").set_index("Date")

df["Lag_1"] = df["Value"].shift(1)
df["MA_3"] = df["Value"].rolling(window=3).mean()
df["MA_5"] = df["Value"].rolling(window=5).mean()
df["MA_7"] = df["Value"].rolling(window=7).mean()
df["MA_14"] = df["Value"].rolling(window=14).mean()

data = df.dropna()

feature_sets = {
    "MA_3": ["Lag_1", "MA_3"],
    "MA_5": ["Lag_1", "MA_5"],
    "MA_7": ["Lag_1", "MA_7"],
    "MA_14": ["Lag_1", "MA_14"]
}

rows = []
for name, features in feature_sets.items():
    X = data[features]
    y = data["Value"]

    split_index = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rows.append([name, round(mean_squared_error(y_test, y_pred), 4)])

result = pd.DataFrame(rows, columns=["MoHinh", "MSE"])
hien_thi_bang(result, "LAB 12 - NC1 - SO SANH CAC CUA SO MOVING AVERAGE")