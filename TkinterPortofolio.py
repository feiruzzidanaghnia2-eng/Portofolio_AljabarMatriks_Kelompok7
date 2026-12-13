## GUI penyelesaian SPL dengan Tkinter
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np


# Fungsi-fungsi penyelesaian SPL
def eliminasi_gauss(A, b):
    n = len(b)
    Aug = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])

    for i in range(n):
        if abs(Aug[i, i]) < 1e-10:
            raise ValueError(
                "Pivot nol ditemukan. Gunakan Gauss-Jordan untuk matriks singular."
            )
        for j in range(i + 1, n):
            faktor = Aug[j, i] / Aug[i, i]
            Aug[j, :] -= faktor * Aug[i, :]

    x = np.zeros(n)

    for i in range(n - 1, -1, -1):
        x[i] = (
            Aug[i, -1] - np.dot(Aug[i, i + 1:n], x[i + 1:n])
        ) / Aug[i, i]

    return x


def eliminasi_gauss_jordan(A, b, tol=1e-10):
    Aug = np.hstack([A.astype(float), b.reshape(-1, 1).astype(float)])
    rows, cols = Aug.shape
    n = cols - 1
    pivots = []
    r = 0

    # Proses reduksi menjadi bentuk Eselon Baris Tereduksi (RREF)
    for c in range(n):
        if r >= rows:
            break
        pivot_row = np.argmax(np.abs(Aug[r:, c])) + r
        if abs(Aug[pivot_row, c]) < tol:
            continue

        # Tukar baris
        Aug[[r, pivot_row]] = Aug[[pivot_row, r]]
        # Normalisasi baris pivot agar elemen utama menjadi 1
        Aug[r] = Aug[r] / Aug[r, c]

        # Nol-kan seluruh elemen di atas dan di bawah pivot
        for i in range(rows):
            if i != r:
                Aug[i] = Aug[i] - Aug[i, c] * Aug[r]

        pivots.append(c)
        r += 1

    Aug[np.abs(Aug) < tol] = 0.0

    # Cek konsistensi (baris 0 = konstanta non-nol)
    for i in range(r, rows):
        if abs(Aug[i, -1]) > tol:
            raise ValueError("Sistem tidak konsisten (tidak memiliki solusi).")

    # Susun teks hasil (mendukung solusi tunggal maupun tak hingga/berparameter)
    free_vars = [c for c in range(n) if c not in pivots]
    param_names = ["t", "s", "r", "u"]

    if len(free_vars) == 0:
        # Solusi tunggal
        hasil_teks = "\n".join([f"x{i + 1} = {Aug[i, -1]:.4f}" for i in range(n)])
    else:
        # Solusi tak hingga banyak (berparameter)
        ekspresi = [""] * n
        for idx, f_col in enumerate(free_vars):
            p_name = param_names[idx] if idx < len(param_names) else f"t{idx+1}"
            ekspresi[f_col] = f"{p_name} (parameter bebas)"

        for row_idx, p_col in enumerate(pivots):
            konstanta = Aug[row_idx, -1]
            suku = []
            if abs(konstanta) > tol or all(abs(Aug[row_idx, f]) <= tol for f in free_vars):
                suku.append(f"{konstanta:.4f}")

            for idx, f_col in enumerate(free_vars):
                koef = -Aug[row_idx, f_col]
                p_name = param_names[idx] if idx < len(param_names) else f"t{idx+1}"
                if abs(koef) > tol:
                    tanda = "+" if koef > 0 and len(suku) > 0 else "-" if koef < 0 else ""
                    nilai = abs(koef)
                    koef_str = "" if abs(nilai - 1.0) < tol else f"{nilai:.4f}"
                    suku.append(f"{tanda} {koef_str}{p_name}".strip())

            ekspresi[p_col] = " ".join(suku)

        hasil_teks = "Solusi Umum (Tak Hingga):\n" + "\n".join(
            [f"x{i + 1} = {ekspresi[i]}" for i in range(n)]
        )

    rref_str = np.array2string(np.round(Aug, 2), separator="  ")
    return f"Matriks RREF [A | b]:\n{rref_str}\n\n{hasil_teks}"


def metode_invers(A, b):
    return np.linalg.inv(A) @ b


def metode_cramer(A, b):
    n = len(b)
    det_A = np.linalg.det(A)
    x = np.zeros(n)

    for i in range(n):
        Ai = A.copy().astype(float)
        Ai[:, i] = b
        x[i] = np.linalg.det(Ai) / det_A

    return x


# Variabel global untuk menyimpan widget Entry
entries = []


def buat_grid():
    global entries

    for widget in frame_grid.winfo_children():
        widget.destroy()

    entries = []
    n = int(spin_n.get())

    for i in range(n):
        baris = []

        for j in range(n + 1):
            e = tk.Entry(
                frame_grid,
                width=6,
                justify="center"
            )
            e.grid(row=i, column=j, padx=3, pady=3)

            if j == n:
                e.config(bg="#FCE9D0")  # Kolom b diberi warna berbeda

            baris.append(e)

        entries.append(baris)


def selesaikan():
    try:
        n = int(spin_n.get())

        data = np.array([
            [float(entries[i][j].get()) for j in range(n + 1)]
            for i in range(n)
        ])

        A = data[:, :n]
        b = data[:, n]
        metode = combo_metode.get()

        if metode == "Eliminasi Gauss":
            x = eliminasi_gauss(A, b)
            hasil = "\n".join([f"x{i + 1} = {x[i]:.4f}" for i in range(n)])

        elif metode == "Eliminasi Gauss-Jordan":
            hasil = eliminasi_gauss_jordan(A, b)

        elif metode == "Matriks Invers":
            if abs(np.linalg.det(A)) < 1e-10:
                raise ValueError(
                    "Determinan A = 0, matriks tidak invertibel"
                )
            x = metode_invers(A, b)
            hasil = "\n".join([f"x{i + 1} = {x[i]:.4f}" for i in range(n)])

        else:  # Metode Cramer
            if abs(np.linalg.det(A)) < 1e-10:
                raise ValueError(
                    "Determinan A = 0, solusi tidak tunggal"
                )
            x = metode_cramer(A, b)
            hasil = "\n".join([f"x{i + 1} = {x[i]:.4f}" for i in range(n)])

        label_hasil.config(text=hasil)

    except Exception as e:
        messagebox.showerror("Error", str(e))


# Membangun jendela utama
root = tk.Tk()
root.title("Penyelesaian Sistem Persamaan Linier")
root.geometry("480x580")

frame_top = tk.Frame(root)
frame_top.pack(pady=10)

tk.Label(
    frame_top,
    text="Ukuran matriks (n):"
).pack(side="left")

spin_n = tk.Spinbox(
    frame_top,
    from_=2,
    to=6,
    width=5
)
spin_n.pack(side="left", padx=5)

tk.Button(
    frame_top,
    text="Buat Grid",
    command=buat_grid
).pack(side="left", padx=5)

frame_grid = tk.Frame(root)
frame_grid.pack(pady=10)

frame_metode = tk.Frame(root)
frame_metode.pack(pady=10)

tk.Label(
    frame_metode,
    text="Metode:"
).pack(side="left")

combo_metode = ttk.Combobox(
    frame_metode,
    values=[
        "Eliminasi Gauss",
        "Eliminasi Gauss-Jordan",
        "Matriks Invers",
        "Cramer"
    ],
    state="readonly",
    width=22
)
combo_metode.current(1)  # Default ke Eliminasi Gauss-Jordan
combo_metode.pack(side="left", padx=5)

tk.Button(
    root,
    text="Selesaikan",
    bg="#4CAF50",
    fg="white",
    command=selesaikan
).pack(pady=15)

label_hasil = tk.Label(
    root,
    text="",
    font=("Consolas", 11),
    justify="left"
)
label_hasil.pack(pady=10)

root.mainloop()