import pandas as pd
import matplotlib.pyplot as plt
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

corr = df[["X", "Y"]].corr().iloc[0, 1]

info = pd.DataFrame({
    "ChiSo": ["TuongQuan_X_Y"],
    "GiaTri": [round(corr, 4)]
})

hien_thi_bang(
    info,
    "BAI 5 - MOI QUAN HE GIUA X VA Y",
    "He so tuong quan cho biet muc do lien he giua hai bien X va Y."
)

plt.figure(figsize=(8, 5))
plt.scatter(df["X"], df["Y"])
plt.title("Moi quan he giua X va Y")
plt.xlabel("X")
plt.ylabel("Y")
plt.tight_layout()
plt.show()