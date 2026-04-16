import pandas as pd
import matplotlib.pyplot as plt
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

group_data = df.groupby("Nhom", as_index=False)["GiaTri"].mean()
group_data.columns = ["Nhom", "GiaTriTrungBinh"]

hien_thi_bang(
    group_data,
    "BAI 2 - GIA TRI TRUNG BINH THEO NHOM",
    "Da nhom du lieu theo Nhom va tinh trung binh cua cot GiaTri."
)

plt.figure(figsize=(8, 5))
plt.bar(group_data["Nhom"], group_data["GiaTriTrungBinh"])
plt.title("Gia tri trung binh theo nhom")
plt.xlabel("Nhom")
plt.ylabel("Gia tri trung binh")
plt.tight_layout()
plt.show()