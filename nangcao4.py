import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

X = df[["X1", "X2"]]
y = df["Y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model1 = LinearRegression()
model1.fit(X_train, y_train)
pred1 = model1.predict(X_test)

model2 = DecisionTreeRegressor(random_state=42)
model2.fit(X_train, y_train)
pred2 = model2.predict(X_test)

result = pd.DataFrame({
    "MoHinh": ["Linear Regression", "Decision Tree Regressor"],
    "MSE": [
        round(mean_squared_error(y_test, pred1), 4),
        round(mean_squared_error(y_test, pred2), 4)
    ],
    "R2": [
        round(r2_score(y_test, pred1), 4),
        round(r2_score(y_test, pred2), 4)
    ]
})

ghi_chu = """NC4:
- Huấn luyện 2 mô hình hồi quy khác nhau
- So sánh theo MSE và R2
- MSE nhỏ hơn và R2 lớn hơn thường tốt hơn
"""

hien_thi_bang(result, "NC4 - SO SANH HAI MO HINH HOI QUY", ghi_chu)