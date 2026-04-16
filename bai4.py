import pandas as pd
import matplotlib.pyplot as plt
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

q1 = df["GiaTri"].quantile(0.25)
q3 = df["GiaTri"].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

outliers = df[(df["GiaTri"] < lower) | (df["GiaTri"] > upper)][["GiaTri"]].copy()

if outliers.empty:
    outliers = pd.DataFrame({"GiaTri": ["Khong co ngoai le ro rang"]})

hien_thi_bang(
    outliers,
    "BAI 4 - CAC GIA TRI NGOAI LE",
    f"Da kiem tra ngoai le bang IQR. Nguong duoi = {lower:.2f}, nguong tren = {upper:.2f}"
)

plt.figure(figsize=(8, 5))
plt.boxplot(df["GiaTri"])
plt.title("Boxplot phat hien ngoai le")
plt.tight_layout()
plt.show()