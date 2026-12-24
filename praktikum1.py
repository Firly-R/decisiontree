import os
import math
from collections import Counter
import pandas as pd

# ==========================================
# FUNGSI DAN PROSEDUR DECISION TREE (ID3)
# ==========================================

# 1. Entropy
def entropy(data):
    n = len(data)
    if n == 0:
        return 0.0
    ent = 0.0
    for c in Counter(data).values():
        p = c / n
        ent -= p * math.log2(p)
    return ent

# 2. Information Gain
def gain(data_input, data_output, fitur_idx):
    subsets = {}
    for x_row, label in zip(data_input, data_output):
        subsets.setdefault(x_row[fitur_idx], []).append(label)
    subset_ent = sum(len(l) / len(data_output) * entropy(l) for l in subsets.values())
    return entropy(data_output) - subset_ent

# 3. Tree Builder (ID3)
def buat_tree(data_input, data_output, feature_indices):
    if len(set(data_output)) == 1:
        return data_output[0]
    if not feature_indices:
        return Counter(data_output).most_common(1)[0][0]

    gains = [(gain(data_input, data_output, i), i) for i in feature_indices]
    gains.sort(key=lambda item: item[0], reverse=True)
    best_gain, best_fitur = gains[0]
    if best_gain <= 1e-9:
        return Counter(data_output).most_common(1)[0][0]

    tree = {best_fitur: {}}
    sisa_fitur = [i for i in feature_indices if i != best_fitur]
    for val in sorted(set(row[best_fitur] for row in data_input)):
        sub_input = [r for r in data_input if r[best_fitur] == val]
        sub_output = [l for r, l in zip(data_input, data_output) if r[best_fitur] == val]
        tree[best_fitur][val] = buat_tree(sub_input, sub_output, sisa_fitur)
    return tree


# ==========================================
# 4. PENGUJIAN (BARU)
# ==========================================
def prediksi(tree, row, default):
    # Telusuri tree sampai bertemu leaf
    while isinstance(tree, dict):
        fitur_idx = next(iter(tree))
        cabang = tree[fitur_idx]
        if row[fitur_idx] not in cabang:  # nilai tidak ada di data latih
            return default
        tree = cabang[row[fitur_idx]]
    return tree

def rmse(aktual, hasil):
    return math.sqrt(sum((a - p) ** 2 for a, p in zip(aktual, hasil)) / len(aktual))

def akurasi(aktual, hasil):
    return sum(a == p for a, p in zip(aktual, hasil)) / len(aktual) * 100


# ==========================================
# DATASET & PRAPROSESING
# ==========================================
fitur = ["Outlook", "Temperatur", "Humidity", "Wind"]
target = "Play"
kamus = {
    "Outlook": {"Sunny": 1, "Overcast": 2, "Rain": 3},
    "Temperatur": {"Hot": 1, "Cool": 2, "Mild": 3},
    "Humidity": {"Normal": 1, "High": 2},
    "Wind": {"Strong": 1, "Weak": 2},
    "Play": {"No": 0, "Yes": 1}
}

def baca_data(nama_file):
    base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
    df = pd.read_excel(os.path.join(base_dir, nama_file), skiprows=2)
    for kolom, k_map in kamus.items():
        df[kolom] = df[kolom].str.strip().map(k_map)
    x = [[int(v) for v in row] for row in df[fitur].values.tolist()]
    y = [int(v) for v in df[target].tolist()]
    return x, y

def tampilkan(tree, indent="  "):
    i = next(iter(tree))
    nama = {v: k for k, v in kamus[fitur[i]].items()}
    for val, anak in tree[i].items():
        if isinstance(anak, dict):
            print(f"{indent}{fitur[i]} = {nama[val]}:")
            tampilkan(anak, indent + "    ")
        else:
            print(f"{indent}{fitur[i]} = {nama[val]} -> {'Yes' if anak else 'No'}")


# ==========================================
# MAIN PROGRAM
# ==========================================
def jalankan(nama_file, n_latih, detail=False):
    x, y = baca_data(nama_file)
    x_latih, y_latih = x[:n_latih], y[:n_latih]
    x_uji, y_uji = x[n_latih:], y[n_latih:]

    print(f"\n===== {nama_file}: {len(x_latih)} data latih, {len(x_uji)} data uji =====")
    print(f"Entropy total = {entropy(y_latih):.3f}")
    for i, nama in enumerate(fitur):
        print(f"Gain {nama:<11}= {gain(x_latih, y_latih, i):.3f}")

    tree = buat_tree(x_latih, y_latih, list(range(len(fitur))))
    print("Decision Tree:", tree)
    tampilkan(tree)

    mayoritas = Counter(y_latih).most_common(1)[0][0]
    hasil = [prediksi(tree, row, mayoritas) for row in x_uji]

    if detail:
        print("\nNo  Aktual  Prediksi  Keterangan")
        for no, (a, p) in enumerate(zip(y_uji, hasil), n_latih + 1):
            print(f"{no:<4}{a:<8}{p:<10}{'Benar' if a == p else 'Salah'}")

    benar = sum(a == p for a, p in zip(y_uji, hasil))
    print(f"\nBenar   = {benar} dari {len(y_uji)}")
    print(f"RMSE    = {rmse(y_uji, hasil):.3f}")
    print(f"Akurasi = {akurasi(y_uji, hasil):.2f}%")

if __name__ == "__main__":
    jalankan("dataset_20.xlsx", n_latih=14, detail=True)
