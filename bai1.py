import pandas as pd
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

summary = pd.DataFrame({
    "Cot": df.columns,
    "KieuDuLieu": df.dtypes.astype(str).values,
    "SoGiaTriThieu": df.isna().sum().values
})

describe_df = df.describe().reset_index()

hien_thi_bang(
    df.head(),
    "BAI 1 - 5 DONG DAU",
    "Da doc file data.csv va hien thi 5 dong dau."
)

hien_thi_bang(
    summary,
    "BAI 1 - THONG TIN DU LIEU",
    "Bang nay cho biet kieu du lieu va so gia tri thieu tung cot."
)

hien_thi_bang(
    describe_df,
    "BAI 1 - THONG KE MO TA CAC COT SO",
    "Thong ke mo ta cac cot so theo yeu cau bai 1."
)