# Dokumentasi Aplikasi Klasifikasi Kelulusan Mahasiswa

## 📋 Daftar Isi
1. [Pengenalan Aplikasi](#pengenalan-aplikasi)
2. [Struktur Proyek](#struktur-proyek)
3. [Algoritma yang Digunakan](#algoritma-yang-digunakan)
4. [Penjelasan Data](#penjelasan-data)
5. [Penjelasan Fitur](#penjelasan-fitur)
6. [Metodologi](#metodologi)
7. [Cara Menggunakan](#cara-menggunakan)

---

## Pengenalan Aplikasi

**Aplikasi Klasifikasi Kelulusan Mahasiswa** adalah sebuah sistem yang menggunakan Machine Learning untuk memprediksi status kelulusan mahasiswa. Aplikasi ini membandingkan dua algoritma klasifikasi populer:

1. **Naive Bayes**: Algoritma probabilistik berbasis Teorema Bayes
2. **Support Vector Machine (SVM)**: Algoritma yang mencari hyperplane optimal

---

## Struktur Proyek

```
UAS PEMVIS/
├── app.py                          # File utama aplikasi Streamlit
├── requirements.txt                # Daftar library yang dibutuhkan
├── data/
│   ├── data_training_kelulusan.xlsx    # Data untuk melatih model (35 sampel)
│   └── data_testing.xlsx               # Data untuk menguji model (5 sampel)
├── models/
│   ├── naive_bayes_model.py       # Implementasi model Naive Bayes
│   └── svm_model.py               # Implementasi model SVM
└── utils/
    └── data_loader.py             # Utility untuk membaca file Excel
```

---

## Algoritma yang Digunakan

### 1. Naive Bayes

**Definisi:**
Naive Bayes adalah algoritma klasifikasi probabilistik yang didasarkan pada Teorema Bayes dengan asumsi bahwa semua fitur bersifat independen (tidak saling mempengaruhi).

**Rumus Teorema Bayes:**
```
P(Y|X) = P(X|Y) × P(Y) / P(X)
```

Di mana:
- P(Y|X) = Probabilitas Y diberikan X (yang ingin kita hitung)
- P(X|Y) = Probabilitas X diberikan Y
- P(Y) = Probabilitas Y (prior)
- P(X) = Probabilitas X

**Keuntungan:**
- ✅ Cepat dan efisien
- ✅ Bekerja baik dengan dataset kecil
- ✅ Mudah diimplementasikan
- ✅ Interpretasi hasil mudah dipahami

**Kelemahan:**
- ❌ Asumsi independensi fitur tidak selalu realistis
- ❌ Kurang baik untuk data yang kompleks

---

### 2. Support Vector Machine (SVM)

**Definisi:**
SVM adalah algoritma supervised learning yang mencari hyperplane (garis pemisah) optimal untuk memisahkan data dari dua kelas berbeda dengan margin maksimal.

**Jenis Kernel:**
- **Linear Kernel**: Untuk data yang dapat dipisahkan secara linear
- **RBF Kernel**: Untuk data yang tidak dapat dipisahkan secara linear (non-linear)
- **Polynomial Kernel**: Untuk pola polynomial

**Keuntungan:**
- ✅ Akurat untuk klasifikasi biner dan multi-kelas
- ✅ Bekerja baik dengan data berdimensi tinggi
- ✅ Fleksibel dengan berbagai kernel
- ✅ Efektif di memori (menggunakan subset data = support vector)

**Kelemahan:**
- ❌ Lambat untuk dataset besar
- ❌ Sensitif terhadap scaling data
- ❌ Sulit diinterpretasi (black box)

---

## Penjelasan Data

### Data Training (data_training_kelulusan.xlsx)
- **Jumlah Sampel**: 35 data mahasiswa
- **Kolom-kolom**:
  - `NIM`: Nomor Induk Mahasiswa
  - `Nama`: Nama mahasiswa
  - `Jenis_Kelamin`: L (Laki-laki) atau P (Perempuan)
  - `Status`: Status pernikahan (Single atau Menikah)
  - `IPK`: Indeks Prestasi Kumulatif (0.0 - 4.0)
  - `Kelas`: Jenis kelas (Reg atau Karyawan)
  - `Wilayah`: Asal wilayah mahasiswa
  - `Label`: Target prediksi (Tepat Waktu atau Tidak Tepat Waktu)

### Data Testing (data_testing.xlsx)
- **Jumlah Sampel**: 5 data mahasiswa
- **Kolom-kolom**: Sama dengan data training (digunakan untuk validasi model)

---

## Penjelasan Fitur

Aplikasi menggunakan **4 fitur (features)** sebagai input untuk model:

### 1. IPK (Indeks Prestasi Kumulatif)
- **Tipe**: Numerik (continuous)
- **Range**: 0.0 - 4.0
- **Penjelasan**: Rata-rata nilai akademik mahasiswa
- **Hubungan dengan Target**: IPK lebih tinggi → kemungkinan lulus tepat waktu lebih besar

### 2. Jenis Kelamin
- **Tipe**: Kategori (categorical)
- **Nilai**: L (Laki-laki) atau P (Perempuan)
- **Encoding**: L=0, P=1
- **Penjelasan**: Jenis kelamin mahasiswa

### 3. Status (Pernikahan)
- **Tipe**: Kategori (categorical)
- **Nilai**: Single atau Menikah
- **Encoding**: Single=0, Menikah=1
- **Penjelasan**: Status pernikahan mahasiswa
- **Hubungan dengan Target**: Mahasiswa yang menikah kemungkinan lulus lebih lama

### 4. Kelas
- **Tipe**: Kategori (categorical)
- **Nilai**: Reg (Reguler) atau Karyawan
- **Encoding**: Reg=0, Karyawan=1
- **Penjelasan**: Jenis kelas yang diambil
- **Hubungan dengan Target**: Kelas karyawan memiliki beban lebih tinggi

### Target (Label)
- **Nilai**: "Tepat Waktu" atau "Tidak Tepat Waktu"
- **Definisi**:
  - **Tepat Waktu**: Mahasiswa lulus sesuai masa studi normal (≈4 tahun)
  - **Tidak Tepat Waktu**: Mahasiswa lulus melebihi masa studi normal

---

## Metodologi

### 1. Preprocessing Data

**Step 1: Load Data**
- Membaca file Excel menggunakan pandas

**Step 2: Encoding Kategori**
- Mengubah data kategori (text) menjadi angka
- Contoh: Jenis_Kelamin (L/P) → (0/1)

**Step 3: Feature Selection**
- Memilih 4 fitur sebagai input: `[IPK, Jenis_Kelamin_encoded, Status_encoded, Kelas_encoded]`
- Target: `Label`

**Step 4: Scaling (untuk SVM)**
- Normalisasi data menggunakan StandardScaler
- Formula: (x - mean) / std_dev
- Alasan: SVM sensitif terhadap skala data

### 2. Training Model

**Naive Bayes:**
- Melatih dengan data training tanpa scaling
- Model mencatat probability distribution setiap fitur per class

**SVM:**
- Melatih dengan data training yang sudah di-scale
- Model mencari hyperplane optimal yang memaksimalkan margin

### 3. Evaluasi Model

**Metrik Evaluasi:**

1. **Akurasi (Accuracy)**
   ```
   Akurasi = (TP + TN) / (TP + TN + FP + FN)
   ```
   - TP: True Positive (prediksi benar, kelas positif)
   - TN: True Negative (prediksi benar, kelas negatif)
   - FP: False Positive (prediksi salah, seharusnya negatif)
   - FN: False Negative (prediksi salah, seharusnya positif)

2. **Cross Validation (5-Fold)**
   - Data training dibagi menjadi 5 bagian (fold)
   - Model dilatih 5 kali, masing-masing menggunakan 4 fold sebagai training dan 1 fold sebagai testing
   - Hasil: rata-rata akurasi dari 5 kali training
   - Keuntungan: Evaluasi lebih stabil dan menggunakan semua data

3. **Confusion Matrix**
   ```
          Prediksi
            Pos  Neg
   Aktual +  TP   FN
          -  FP   TN
   ```

4. **Classification Report**
   - Precision: TP / (TP + FP) - Dari yang diprediksi positif, berapa yang benar
   - Recall: TP / (TP + FN) - Dari yang seharusnya positif, berapa yang terdeteksi
   - F1-Score: Harmonic mean dari Precision dan Recall

---

## Cara Menggunakan

### 1. Instalasi Dependencies
```bash
pip install -r requirements.txt
```

### 2. Menjalankan Aplikasi
```bash
streamlit run app.py
```

### 3. Mengakses Aplikasi
- Buka browser
- Pergi ke: `http://localhost:8501`

### 4. Navigasi Menu

#### Menu 1: Home
- Pengenalan aplikasi
- Informasi tentang fitur dan metodologi
- Dataset summary

#### Menu 2: Klasifikasi Naive Bayes
- Klik "Proses Klasifikasi Naive Bayes"
- Lihat hasil prediksi pada 5 data testing
- Lihat akurasi pada training, testing, dan cross validation

#### Menu 3: Klasifikasi SVM
- Klik "Proses Klasifikasi SVM"
- Lihat hasil prediksi pada 5 data testing
- Lihat akurasi pada training, testing, dan cross validation

#### Menu 4: Perbandingan Metode
- Klik "Hitung Perbandingan (5-Fold Cross Validation)"
- Membandingkan 3 model:
  - Naive Bayes
  - SVM Linear
  - SVM RBF
- Lihat akurasi rata-rata dan detail per fold
- Lihat grafik perbandingan
- Lihat kesimpulan tentang model terbaik

---

## Interpretasi Hasil

### Skenario 1: SVM RBF Menang
**Makna**: Data kelulusan mahasiswa memiliki pola **non-linear**
- Hubungan antara fitur dan kelulusan tidak dapat dipisahkan dengan garis lurus
- Kernel RBF lebih efektif menangkap kompleksitas ini

### Skenario 2: SVM Linear Menang
**Makna**: Data kelulusan mahasiswa memiliki pola **linear**
- Hubungan antara fitur dan kelulusan dapat dipisahkan dengan hyperplane linear
- Model lebih sederhana tapi cukup akurat

### Skenario 3: Naive Bayes Menang
**Makna**: Asumsi **independensi fitur** efektif untuk dataset ini
- Fitur-fitur bekerja independen dalam menentukan kelulusan
- Model sederhana tapi powerful

---

## Kesimpulan

Aplikasi ini adalah alat edukatif yang membantu memahami:
1. Bagaimana Machine Learning digunakan untuk klasifikasi
2. Perbandingan antara Naive Bayes dan SVM
3. Pentingnya preprocessing dan feature selection
4. Evaluasi model menggunakan cross validation

Hasil prediksi dapat digunakan oleh institusi pendidikan untuk:
- Mengidentifikasi mahasiswa yang berisiko lulus terlambat
- Memberikan intervensi atau bimbingan khusus
- Meningkatkan efisiensi dan kualitas pendidikan

---

**Dibuat untuk**: Jurnal Tugas Akhir Semester (UAS) Pemrograman Visual
**Tanggal**: Januari 2026
