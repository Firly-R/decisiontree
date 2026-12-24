# Pengujian ID3 dengan data UCI Car Evaluation (1728 data)
# Letakkan satu folder dengan praktikum1.py dan dataset_car.xlsx
import os
import random
from collections import Counter
import pandas as pd
from praktikum1 import gain, buat_tree, prediksi, rmse, akurasi

folder = os.path.dirname(os.path.abspath(__file__))
df = pd.read_excel(os.path.join(folder, "dataset_car.xlsx"), dtype=str)
fitur = list(df.columns[:-1])

# Urutan kelas dibuat bertingkat agar RMSE bermakna
kelas = {"unacc": 0, "acc": 1, "good": 2, "vgood": 3}
x = df[fitur].values.tolist()
y = [kelas[v] for v in df["class"]]

# Data asli tersusun berurutan, jadi harus diacak dulu
urutan = list(range(len(x)))
random.seed(42)
random.shuffle(urutan)
n_latih = int(0.8 * len(x))
x_latih = [x[i] for i in urutan[:n_latih]]
y_latih = [y[i] for i in urutan[:n_latih]]
x_uji = [x[i] for i in urutan[n_latih:]]
y_uji = [y[i] for i in urutan[n_latih:]]

for i, nama in enumerate(fitur):
    print(f"Gain {nama:<9}= {gain(x_latih, y_latih, i):.3f}")

tree = buat_tree(x_latih, y_latih, list(range(len(fitur))))
mayoritas = Counter(y_latih).most_common(1)[0][0]
hasil = [prediksi(tree, r, mayoritas) for r in x_uji]

benar = sum(a == p for a, p in zip(y_uji, hasil))
print(f"Data latih = {len(x_latih)}, data uji = {len(x_uji)}")
print(f"Akar pohon = {fitur[next(iter(tree))]}")
print(f"Benar      = {benar} dari {len(y_uji)}")
print(f"RMSE       = {rmse(y_uji, hasil):.3f}")
print(f"Akurasi    = {akurasi(y_uji, hasil):.2f}%")
