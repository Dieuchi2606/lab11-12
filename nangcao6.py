import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report
from gui_helper import hien_thi_bang

df = pd.read_csv("data.csv")

X = df[["X1", "X2"]]
y = df["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, columns=["DuDoan_0", "DuDoan_1"], index=["ThucTe_0", "ThucTe_1"]).reset_index()
cm_df.columns = ["Nhom"] + list(cm_df.columns[1:])

report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose().reset_index()
report_df = report_df.round(4)

hien_thi_bang(
    cm_df,
    "NC6 - CONFUSION MATRIX",
    "Bang nay cho biet mo hinh dang du doan dung va nham giua cac lop nhu the nao."
)

hien_thi_bang(
    report_df,
    "NC6 - CLASSIFICATION REPORT",
    "Cac chi so precision, recall, f1-score dung de danh gia mo hinh phan loai."
)