import tkinter as tk
from tkinter import ttk

def hien_thi_bang(df, title, ghi_chu=""):
    root = tk.Tk()
    root.title(title)
    root.state("zoomed")

    tk.Label(root, text=title, font=("Arial", 16, "bold")).pack(pady=10)

    frame = tk.Frame(root)
    frame.pack(fill="both", expand=True, padx=10, pady=10)

    columns = list(df.columns)
    tree = ttk.Treeview(frame, columns=columns, show="headings")
    tree.pack(side="left", fill="both", expand=True)

    scroll_y = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    scroll_y.pack(side="right", fill="y")

    scroll_x = ttk.Scrollbar(root, orient="horizontal", command=tree.xview)
    scroll_x.pack(fill="x", padx=10)

    tree.configure(yscrollcommand=scroll_y.set, xscrollcommand=scroll_x.set)

    for col in columns:
        tree.heading(col, text=col)
        tree.column(col, width=140, anchor="center")

    for _, row in df.iterrows():
        tree.insert("", tk.END, values=list(row))

    if ghi_chu:
        frame_info = tk.Frame(root, bd=2, relief="groove", padx=10, pady=8)
        frame_info.pack(fill="x", padx=10, pady=10)

        tk.Label(frame_info, text="GIAI THICH", font=("Arial", 13, "bold"), fg="blue").pack(anchor="w")
        tk.Label(
            frame_info,
            text=ghi_chu,
            font=("Arial", 11),
            justify="left",
            anchor="w",
            wraplength=1200
        ).pack(anchor="w")

    root.mainloop()