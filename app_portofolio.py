import streamlit as st
import numpy as np
import pandas as pd

st.set_page_config(page_title="Dashboard Arus Lalu Lintas - Kelompok 7", layout="wide")

# RREF (Gauss-Jordan)
def compute_rref(M, tol=1e-10):
    A = M.astype(float).copy()
    rows, cols = A.shape
    pivots = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        pivot_row = np.argmax(np.abs(A[r:, c])) + r
        if np.abs(A[pivot_row, c]) < tol:
            continue
        A[[r, pivot_row]] = A[[pivot_row, r]]
        A[r] = A[r] / A[r, c]
        for i in range(rows):
            if i != r:
                A[i] = A[i] - A[i, c] * A[r]
        pivots.append(c)
        r += 1
    A[np.abs(A) < tol] = 0.0
    return A, pivots

# Basis Ruang Null menggunakan RREF
def compute_nullspace(M, tol=1e-10):
    rref_mat, pivots = compute_rref(M, tol)
    _, cols = M.shape
    free_vars = [c for c in range(cols) if c not in pivots]
    basis = []
    for free in free_vars:
        vec = np.zeros(cols)
        vec[free] = 1.0
        for r, p in enumerate(pivots):
            vec[p] = -rref_mat[r, free]
        vec[np.abs(vec) < tol] = 0.0
        basis.append(vec)
    return basis

st.title("Dashboard Analisis Arus Lalu Lintas 4 Simpang")

# Sidebar Input Parameter
st.sidebar.header("Parameter Arus Simpang (Kendaraan/Menit)")
in_A = st.sidebar.number_input("Simpang A (Masuk)", value=100, step=5)
out_B = st.sidebar.number_input("Simpang B (Keluar)", value=40, step=5)
in_C = st.sidebar.number_input("Simpang C (Masuk)", value=20, step=5)
out_D = st.sidebar.number_input("Simpang D (Keluar)", value=80, step=5)

# Matriks A dan vektor b
A = np.array([
    [1,  1,  0, 0],
    [1,  0, -1, 0],
    [0,  0, -1, 1],
    [0,  1,  0, 1]
], dtype=float)

b = np.array([in_A, out_B, in_C, out_D], dtype=float)

# Tampilan
tab1, tab2, tab3 = st.tabs([
    "Solusi SPL", 
    "Analisis Matriks", 
    "Uji Inkonsistensi (Least Squares)"
])

with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("1. Sistem Persamaan Linier ($Ax = b$)")
        st.write("**Matriks Koefisien ($A$):**")
        df_A = pd.DataFrame(
            A, 
            columns=["x1 (A→B)", "x2 (A→D)", "x3 (B→C)", "x4 (C→D)"], 
            index=["Simpang A", "Simpang B", "Simpang C", "Simpang D"]
        )
        st.dataframe(df_A, use_container_width=True)
        
        st.write("**Vektor Konstanta ($b$):**")
        df_b = pd.DataFrame(
            b,
            columns=["Arus Bersih (kendaraan/menit)"],
            index=["Simpang A (Masuk)", "Simpang B (Keluar)", "Simpang C (Masuk)", "Simpang D (Keluar)"]
        )
        st.dataframe(df_b, use_container_width=True)

    with col2:
        st.subheader("2. Hasil Penyelesaian SPL")
        Ab = np.column_stack((A, b))
        rank_A = np.linalg.matrix_rank(A)
        rank_Ab = np.linalg.matrix_rank(Ab)
        
        if rank_A == rank_Ab:
            st.success(f"✅ Sistem Konsisten! Rank(A) = {rank_A}, Rank([A|b]) = {rank_Ab}")
            st.info("Karena Rank(A) = 3 < 4 (jumlah variabel), sistem memiliki **tak hingga banyak solusi** dengan 1 parameter bebas ($x_4 = t$).")
            
            # Rentang parameter t yang valid (arus non-negatif)
            t_min = max(0.0, float(in_C), float(in_C - out_B))
            t_max = min(float(out_D), float(in_A - out_B + in_C))
            
            if t_min <= t_max:
                if t_min == t_max:
                    t_val = t_min
                    st.write(f"Nilai parameter tunggal yang memenuhi: $t = {t_val}$")
                else:
                    t_val = st.slider(
                        "Pilih Nilai Parameter Bebas ($x_4 = t$):", 
                        min_value=t_min, 
                        max_value=t_max, 
                        value=(t_min + t_max) / 2.0
                    )
                x4 = t_val
                x3 = x4 - in_C
                x1 = out_B + x3
                x2 = in_A - x1
                
                st.write("**Debit Arus Tiap Ruas Jalan:**")
                res_df = pd.DataFrame({
                    "Ruas Jalan": ["x1 (A → B)", "x2 (A → D)", "x3 (B → C)", "x4 (C → D)"],
                    "Persamaan Umum": [
                        f"{out_B - in_C} + t",
                        f"{in_A - out_B + in_C} - t",
                        f"{-in_C} + t",
                        "t"
                    ],
                    "Debit (kendaraan/menit)": [x1, x2, x3, x4]
                })
                st.table(res_df)
            else:
                st.warning("Tidak ada solusi non-negatif yang memenuhi batas fisik lalu lintas satu arah.")
        else:
            st.error(f"❌ Sistem Tidak Konsisten! Rank(A) = {rank_A} ≠ Rank([A|b]) = {rank_Ab}. Total kendaraan masuk ≠ keluar.")

with tab2:
    st.subheader("Analisis Properti Matriks A (Verifikasi Perhitungan Manual)")
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. RREF (Bentuk Eselon Baris Tereduksi)**")
        rref_mat, pivots = compute_rref(A)
        st.dataframe(pd.DataFrame(np.round(rref_mat, 4), columns=["x1", "x2", "x3", "x4"]), use_container_width=True)
        st.write("Indeks Kolom Pivot (berbasis 0):", pivots, f"→ **Rank(A) = {len(pivots)}**")
        
        st.markdown("**2. Basis Ruang Null ($Null(A)$)**")
        nullspace = compute_nullspace(A)
        for idx, vec in enumerate(nullspace):
            st.write(f"Basis v{idx+1}:", np.round(vec, 4))
        
        st.markdown("**3. Solusi Norma Terkecil (Minimum Norm via Pseudoinverse)**")
        x_min_norm = np.linalg.pinv(A) @ b
        st.write("x_min:", np.round(x_min_norm, 4))
        st.write("Norma Euclidean $\|x_{min}\|_2$:", round(float(np.linalg.norm(x_min_norm)), 4))

    with c2:
        st.markdown("**4. Nilai Eigen & Vektor Eigen**")
        eigvals, eigvecs = np.linalg.eig(A)
        st.write("Nilai Eigen ($\lambda$):", np.round(eigvals.real, 4))
        st.write("Matriks Vektor Eigen ($P$):")
        st.dataframe(pd.DataFrame(np.round(eigvecs.real, 4), columns=["v1", "v2", "v3", "v4"]), use_container_width=True)
        
        st.markdown("**5. Dekomposisi Nilai Singular (SVD)**")
        U, S, Vt = np.linalg.svd(A)
        st.write("Nilai Singular ($\sigma$):", np.round(S, 4))
        
        sparsity = 1.0 - (np.count_nonzero(A) / float(A.size))
        st.markdown(f"**6. Sparsitas Matriks:** `{sparsity*100:.1f}%` ({A.size - np.count_nonzero(A)} elemen nol dari {A.size} elemen)")

with tab3:
    st.subheader("Simulasi Kuadrat Terkecil (Least Squares) Jika Data Rusak")
    st.write("Ubah nilai vektor $b$ menjadi tidak konsisten untuk menguji estimasi *Least Squares*:")
    
    b4_err = st.number_input("Simulasi Pembacaan Sensor Simpang D (Default error = 90):", value=90, step=5)
    b_err = np.array([in_A, out_B, in_C, b4_err], dtype=float)
    
    x_ls = np.linalg.pinv(A) @ b_err
    r_vec = b_err - A @ x_ls
    
    ls_df = pd.DataFrame({
        "Ruas Jalan": ["x1 (A → B)", "x2 (A → D)", "x3 (B → C)", "x4 (C → D)"],
        "Estimasi Kuadrat Terkecil (x̂)": np.round(x_ls, 4)
    })
    st.table(ls_df)
    
    st.write("**Vektor $b_{baru}$:**", b_err)
    st.write("**Vektor Residual ($r = b_{baru} - A\hat{x}$):**", np.round(r_vec, 4))
    st.write("**Norma Residual ($\|r\|_2$):**", round(float(np.linalg.norm(r_vec)), 4))