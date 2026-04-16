import pandas as pd
import numpy as np

np.random.seed(42)

n = 60
x = np.arange(1, n + 1)
x1 = np.random.randint(1, 20, size=n)
x2 = np.random.randint(1, 20, size=n)
y = 2.5 * x + np.random.normal(0, 8, size=n)
gia_tri = np.random.normal(50, 12, size=n).round(2)
nhom = np.random.choice(["A", "B", "C"], size=n)
label = ((x1 + x2) > 20).astype(int)

df = pd.DataFrame({
    "Nhom": nhom,
    "GiaTri": gia_tri,
    "X": x,
    "Y": y.round(2),
    "X1": x1,
    "X2": x2,
    "Label": label
})

df.to_csv("data.csv", index=False, encoding="utf-8-sig")
print("Da tao file data.csv")