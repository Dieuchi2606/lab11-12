import pandas as pd
import matplotlib.pyplot as plt
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

mo_ta = pd.DataFrame({
    "ThongTin": ["Min", "Max", "Mean", "Median"],
    "GiaTri": [
        round(df["GiaTri"].min(), 2),
        round(df["GiaTri"].max(), 2),
        round(df["GiaTri"].mean(), 2),
        round(df["GiaTri"].median(), 2)
    ]
})

hien_thi_bang(
    mo_ta,
    "BAI 3 - THONG TIN COT GIATRI",
    "Dung histogram de xem phan phoi du lieu va nhan xet du lieu tap trung o vung nao."
)

plt.figure(figsize=(8, 5))
plt.hist(df["GiaTri"], bins=10)
plt.title("Phan phoi du lieu GiaTri")
plt.xlabel("GiaTri")
plt.ylabel("Tan suat")
plt.tight_layout()
plt.show()