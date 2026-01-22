"""
==========================================
APLIKASI KLASIFIKASI KELULUSAN MAHASISWA
==========================================
Aplikasi untuk mengklasifikasikan status kelulusan mahasiswa
menggunakan algoritma Naive Bayes dan Support Vector Machine (SVM)

Fitur Utama:
- Klasifikasi Naive Bayes
- Klasifikasi SVM
- Perbandingan performa kedua metode menggunakan Cross Validation
"""

# ========== IMPORT LIBRARY ==========
import streamlit as st  # Library untuk membuat web app interaktif
from utils.data_loader import DataLoader  # Utility untuk load file Excel
from models.naive_bayes_model import NaiveBayesModel  # Model Naive Bayes
from models.svm_model import SVMModel  # Model SVM
from sklearn.metrics import confusion_matrix, classification_report  # Evaluasi model
from sklearn.model_selection import cross_val_score  # Cross validation
from sklearn.preprocessing import LabelEncoder, StandardScaler  # Preprocessing data
from sklearn.naive_bayes import GaussianNB  # Algoritma Naive Bayes
from sklearn.svm import SVC  # Algoritma SVM
import pandas as pd  # Library untuk manipulasi data

# ========== KONFIGURASI STREAMLIT ==========
# Mengatur konfigurasi halaman web
st.set_page_config(
    page_title="Klasifikasi Kelulusan Mahasiswa",  # Judul tab browser
    layout="centered"  # Layout halaman (centered atau wide)
)

# ========== SIDEBAR MENU ==========
# Membuat menu navigasi di sidebar
menu = st.sidebar.radio(
    "Menu Utama",  # Label menu
    [
        "Home",
        "Klasifikasi Naive Bayes",
        "Klasifikasi SVM",
        "Perbandingan Metode"
    ]
)

# ========== LOAD DATA ==========
# Membaca file Excel untuk data training dan testing
loader = DataLoader()
train_df = loader.load_excel("data/data_training_kelulusan.xlsx")  # Load data training
test_df = loader.load_excel("data/data_testing.xlsx")  # Load data testing

# ========== PREPROCESSING DATA ==========
# Mengubah data kategori menjadi angka (encoding)

# Membuat LabelEncoder untuk setiap variabel kategori
le_jk = LabelEncoder()  # Encoder untuk Jenis Kelamin (L/P)
le_status = LabelEncoder()  # Encoder untuk Status (Single/Menikah)
le_kelas = LabelEncoder()  # Encoder untuk Kelas (Reg/Karyawan)

# Melakukan encoding pada data training
train_df['Jenis_Kelamin_encoded'] = le_jk.fit_transform(train_df['Jenis_Kelamin'])
train_df['Status_encoded'] = le_status.fit_transform(train_df['Status'])
train_df['Kelas_encoded'] = le_kelas.fit_transform(train_df['Kelas'])

# Melakukan encoding pada data testing (menggunakan encoder dari training)
test_df['Jenis_Kelamin_encoded'] = le_jk.transform(test_df['Jenis_Kelamin'])
test_df['Status_encoded'] = le_status.transform(test_df['Status'])
test_df['Kelas_encoded'] = le_kelas.transform(test_df['Kelas'])

# ========== PEMILIHAN FITUR (FEATURES) ==========
# Menentukan kolom-kolom mana yang akan digunakan sebagai input model
feature_cols = ['IPK', 'Jenis_Kelamin_encoded', 'Status_encoded', 'Kelas_encoded']

# Memisahkan features (X) dan target (y) untuk data training
X_train = train_df[feature_cols]  # Input training (features)
y_train = train_df['Label']  # Output training (target: Tepat Waktu / Tidak Tepat Waktu)

# Memisahkan features (X) dan target (y) untuk data testing
X_test = test_df[feature_cols]  # Input testing (features)

# ========== SCALING FITUR UNTUK SVM ==========
# SVM sensitif terhadap skala data, jadi kita normalisasi menggunakan StandardScaler
scaler = StandardScaler()  # Membuat scaler untuk normalisasi
X_train_scaled = scaler.fit_transform(X_train)  # Normalisasi data training
X_test_scaled = scaler.transform(X_test)  # Normalisasi data testing

# ========== CEK LABEL TESTING DATA ==========
# Mengecek apakah data testing sudah memiliki kolom Label (target)
has_label = 'Label' in test_df.columns
if has_label:
    y_test = test_df['Label']  # Jika ada, ambil label testing

# ========================================
# HALAMAN HOME - PENGENALAN APLIKASI
# ========================================
if menu == "Home":
    st.title("🎓 Aplikasi Klasifikasi Kelulusan Mahasiswa")
    
    st.write("""
    Selamat datang di aplikasi klasifikasi kelulusan mahasiswa!
    
    Aplikasi ini menggunakan **data dari dosen** untuk memprediksi
    kelulusan mahasiswa berdasarkan atribut seperti:
    - IPK (Indeks Prestasi Kumulatif)
    - Jenis Kelamin
    - Status Pernikahan
    - Jenis Kelas yang diambil
    """)
    
    st.markdown("---")
    st.subheader("📊 Tentang Aplikasi")
    st.info("""
    **Fitur-fitur Utama:**
    - **Klasifikasi Naive Bayes**: Memprediksi kelulusan menggunakan algoritma Naive Bayes Probabilistik
    - **Klasifikasi SVM**: Memprediksi kelulusan menggunakan algoritma Support Vector Machine
    - **Perbandingan Metode**: Membandingkan performa kedua algoritma dengan metode Cross Validation
    
    **Hasil Prediksi:**
    - **Tepat Waktu**: Mahasiswa diperkirakan lulus tepat waktu
    - **Tidak Tepat Waktu**: Mahasiswa diperkirakan lulus terlambat atau tidak lulus
    """)
    
    st.subheader("🔬 Metodologi")
    st.write("""
    Aplikasi ini menggunakan:
    1. **Data Training**: 35 data mahasiswa untuk melatih model
    2. **Data Testing**: 5 data mahasiswa untuk menguji model
    3. **Features**: 4 atribut input (IPK, Jenis Kelamin, Status, Kelas)
    4. **Target**: 2 kelas output (Tepat Waktu / Tidak Tepat Waktu)
    """)

# ========================================
# HALAMAN KLASIFIKASI NAIVE BAYES
# ========================================
elif menu == "Klasifikasi Naive Bayes":
    st.title("🤖 Klasifikasi Kelulusan - Naive Bayes")
    
    st.write("""
    **Naive Bayes** adalah algoritma klasifikasi yang didasarkan pada **Teorema Bayes**.
    Algoritma ini mengasumsikan bahwa setiap fitur bersifat independen (saling tidak bergantung).
    
    **Keuntungan:**
    - Cepat dan efisien
    - Bekerja baik dengan data kecil
    - Mudah diimplementasikan
    """)
    
    # Tombol untuk menjalankan klasifikasi
    if st.button("🚀 Proses Klasifikasi Naive Bayes"):
        # Membuat instance model Naive Bayes
        nb = NaiveBayesModel()
        
        # Melatih model dengan data training
        nb.train(X_train, y_train)
        
        # Melakukan prediksi pada data testing
        pred = nb.predict(X_test)
        
        # Membuat dataframe hasil prediksi
        hasil = test_df.copy()
        hasil['Prediksi'] = pred  # Menambahkan kolom prediksi
        
        # Menampilkan hasil prediksi
        st.subheader("📋 Hasil Prediksi")
        st.dataframe(hasil[['NIM', 'Nama', 'IPK', 'Label', 'Prediksi']])
        
        # Menghitung dan menampilkan akurasi jika ada label testing
        if has_label:
            # Hitung akurasi pada testing data
            acc_test = nb.evaluate(X_test, y_test)
            
            # Hitung akurasi pada training data
            acc_train = nb.evaluate(X_train, y_train)
            
            # Hitung cross validation score (5-fold)
            nb_cv = GaussianNB()
            cv_scores = cross_val_score(nb_cv, X_train, y_train, cv=5)
            
            # Tampilkan metrics
            st.subheader("📊 Performa Model Naive Bayes")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Akurasi Training", f"{acc_train:.2%}")
            with col2:
                st.metric("Akurasi Testing", f"{acc_test:.2%}")
            with col3:
                st.metric("Cross Val (Rata-rata)", f"{cv_scores.mean():.2%}")
            
            st.info(f"📋 Rincian Cross Validation (5-Fold): {[f'{s:.2%}' for s in cv_scores]}")
            
            # Penjelasan
            st.write("""
            **Interpretasi Hasil:**
            - **Akurasi Training**: Seberapa akurat model pada data training
            - **Akurasi Testing**: Seberapa akurat model pada data testing (lebih penting)
            - **Cross Validation**: Akurasi rata-rata dari 5 pembagian data yang berbeda
            """)

# ========================================
# HALAMAN KLASIFIKASI SVM
# ========================================
elif menu == "Klasifikasi SVM":
    st.title("🤖 Klasifikasi Kelulusan - Support Vector Machine (SVM)")
    
    st.write("""
    **Support Vector Machine (SVM)** adalah algoritma klasifikasi yang mencari **hyperplane optimal**
    untuk memisahkan dua kelas data. SVM bekerja baik dengan data berdimensi tinggi.
    
    **Keuntungan:**
    - Akurat untuk klasifikasi biner dan multi-kelas
    - Bekerja baik dengan data berdimensi tinggi
    - Fleksibel dengan berbagai kernel (linear, RBF, polynomial)
    """)
    
    # Tombol untuk menjalankan klasifikasi
    if st.button("🚀 Proses Klasifikasi SVM"):
        # Membuat instance model SVM
        svm = SVMModel()
        
        # Melatih model dengan data training yang sudah di-scale
        svm.train(X_train_scaled, y_train)
        
        # Melakukan prediksi pada data testing yang sudah di-scale
        pred = svm.predict(X_test_scaled)
        
        # Membuat dataframe hasil prediksi
        hasil = test_df.copy()
        hasil['Prediksi'] = pred  # Menambahkan kolom prediksi
        
        # Menampilkan hasil prediksi
        st.subheader("📋 Hasil Prediksi")
        st.dataframe(hasil[['NIM', 'Nama', 'IPK', 'Label', 'Prediksi']])
        
        # Menghitung dan menampilkan akurasi jika ada label testing
        if has_label:
            # Hitung akurasi pada testing data
            acc_test = svm.evaluate(X_test_scaled, y_test)
            
            # Hitung akurasi pada training data
            acc_train = svm.evaluate(X_train_scaled, y_train)
            
            # Hitung cross validation score (5-fold) dengan kernel linear
            svm_cv = SVC(kernel='linear', random_state=42)
            cv_scores = cross_val_score(svm_cv, X_train_scaled, y_train, cv=5)
            
            # Tampilkan metrics
            st.subheader("📊 Performa Model SVM")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Akurasi Training", f"{acc_train:.2%}")
            with col2:
                st.metric("Akurasi Testing", f"{acc_test:.2%}")
            with col3:
                st.metric("Cross Val (Rata-rata)", f"{cv_scores.mean():.2%}")
            
            st.info(f"📋 Rincian Cross Validation (5-Fold): {[f'{s:.2%}' for s in cv_scores]}")
            
            # Penjelasan
            st.write("""
            **Interpretasi Hasil:**
            - **Akurasi Training**: Seberapa akurat model pada data training
            - **Akurasi Testing**: Seberapa akurat model pada data testing (lebih penting)
            - **Cross Validation**: Akurasi rata-rata dari 5 pembagian data yang berbeda
            """)

# ========================================
# HALAMAN PERBANDINGAN METODE
# ========================================
elif menu == "Perbandingan Metode":
    st.title("⚖️ Perbandingan Naive Bayes vs SVM")
    
    st.write("""
    Halaman ini membandingkan performa **Naive Bayes** dan **SVM** menggunakan metode **Cross Validation**.
    
    **Mengapa Cross Validation?**
    - Memberikan evaluasi yang lebih stabil dan reliabel
    - Menggunakan seluruh data training (tidak hanya sebagian)
    - Mengurangi bias dari pembagian training-testing yang acak
    """)
    
    # Tombol untuk menjalankan perbandingan
    if st.button("⚡ Hitung Perbandingan (5-Fold Cross Validation)"):
        # ===== MELATIH KETIGA MODEL =====
        # Membuat instance model Naive Bayes
        nb_model = GaussianNB()
        
        # Membuat instance model SVM dengan kernel linear
        svm_linear_model = SVC(kernel='linear', random_state=42)
        
        # Membuat instance model SVM dengan kernel RBF (Radial Basis Function)
        svm_rbf_model = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
        
        # ===== CROSS VALIDATION (5-FOLD) =====
        # Melakukan cross validation untuk Naive Bayes
        # Data dibagi menjadi 5 fold, melatih dan menguji model sebanyak 5 kali
        cv_nb = cross_val_score(nb_model, X_train, y_train, cv=5)
        
        # Melakukan cross validation untuk SVM Linear
        # Menggunakan data yang sudah di-scale
        cv_svm_linear = cross_val_score(svm_linear_model, X_train_scaled, y_train, cv=5)
        
        # Melakukan cross validation untuk SVM RBF
        # Menggunakan data yang sudah di-scale
        cv_svm_rbf = cross_val_score(svm_rbf_model, X_train_scaled, y_train, cv=5)
        
        # ===== MENGHITUNG RATA-RATA AKURASI =====
        # Menghitung akurasi rata-rata dari 5 fold
        acc_nb = cv_nb.mean()
        acc_svm_linear = cv_svm_linear.mean()
        acc_svm_rbf = cv_svm_rbf.mean()
        
        # ===== MENAMPILKAN AKURASI RINGKAS =====
        st.subheader("📊 Akurasi Rata-Rata (5-Fold Cross Validation)")
        st.write("""
        Tabel di bawah menampilkan akurasi rata-rata dan standar deviasi dari setiap model.
        **Standar Deviasi** menunjukkan variabilitas akurasi antar fold (semakin kecil semakin konsisten).
        """)
        
        # Membuat 3 kolom untuk menampilkan metric
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Menampilkan metrik Naive Bayes
            st.metric(
                "Naive Bayes",
                f"{acc_nb:.2%}",  # Akurasi rata-rata
                f"±{cv_nb.std():.2%}"  # Standar deviasi
            )
        
        with col2:
            # Menampilkan metrik SVM Linear
            st.metric(
                "SVM Linear",
                f"{acc_svm_linear:.2%}",  # Akurasi rata-rata
                f"±{cv_svm_linear.std():.2%}"  # Standar deviasi
            )
        
        with col3:
            # Menampilkan metrik SVM RBF
            st.metric(
                "SVM RBF",
                f"{acc_svm_rbf:.2%}",  # Akurasi rata-rata
                f"±{cv_svm_rbf.std():.2%}"  # Standar deviasi
            )
        
        # ===== GRAFIK PERBANDINGAN AKURASI =====
        st.subheader("📈 Visualisasi Perbandingan Akurasi")
        st.write("Grafik bar di bawah menunjukkan perbandingan akurasi ketiga model secara visual.")
        
        # Membuat dictionary untuk data grafik
        comparison_data = {
            "Naive Bayes": acc_nb,
            "SVM Linear": acc_svm_linear,
            "SVM RBF": acc_svm_rbf
        }
        
        # Menampilkan grafik bar
        st.bar_chart(comparison_data)
        
        # ===== DETAIL AKURASI PER FOLD =====
        st.markdown("---")
        st.subheader("📋 Rincian Akurasi Setiap Fold")
        st.write("""
        Tabel di bawah menunjukkan akurasi model pada setiap fold (bagian) dari cross validation.
        Ini membantu melihat konsistensi model: jika nilai antar fold mirip, model lebih konsisten.
        """)
        
        # Membuat 3 kolom untuk detail fold
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Menampilkan detail Naive Bayes
            st.write("**Naive Bayes**")
            for i, score in enumerate(cv_nb, 1):
                st.write(f"Fold {i}: {score:.2%}")
        
        with col2:
            # Menampilkan detail SVM Linear
            st.write("**SVM Linear (Kernel Linear)**")
            for i, score in enumerate(cv_svm_linear, 1):
                st.write(f"Fold {i}: {score:.2%}")
        
        with col3:
            # Menampilkan detail SVM RBF
            st.write("**SVM RBF (Kernel RBF)**")
            for i, score in enumerate(cv_svm_rbf, 1):
                st.write(f"Fold {i}: {score:.2%}")
        
        # ===== ANALISIS DAN KESIMPULAN =====
        st.markdown("---")
        st.subheader("✅ Analisis & Kesimpulan")
        
        # Menentukan model dengan akurasi terbaik
        best_acc = max(acc_nb, acc_svm_linear, acc_svm_rbf)
        
        # Membuat tabel perbandingan
        comparison_table = pd.DataFrame({
            'Model': ['Naive Bayes', 'SVM Linear', 'SVM RBF'],
            'Akurasi': [f"{acc_nb:.2%}", f"{acc_svm_linear:.2%}", f"{acc_svm_rbf:.2%}"],
            'Std Dev': [f"±{cv_nb.std():.2%}", f"±{cv_svm_linear.std():.2%}", f"±{cv_svm_rbf.std():.2%}"]
        })
        
        st.write("**Ringkasan Perbandingan:**")
        st.dataframe(comparison_table, use_container_width=True)
        
        # Menampilkan kesimpulan berdasarkan model terbaik
        if acc_svm_rbf == best_acc:
            st.success(f"""
            🏆 **PEMENANG: SVM RBF (Support Vector Machine dengan Kernel RBF)**
            
            SVM RBF mencapai akurasi tertinggi yaitu **{acc_svm_rbf:.2%}**
            
            **Perbandingan Selisih Akurasi:**
            - Lebih baik dari Naive Bayes sebesar: **{(acc_svm_rbf - acc_nb):.2%}**
            - Lebih baik dari SVM Linear sebesar: **{(acc_svm_rbf - acc_svm_linear):.2%}**
            """)
            
            st.info("""
            **Interpretasi Hasil:**
            
            Kernel RBF (Radial Basis Function) lebih efektif dalam menangkap pola **non-linear** 
            dalam data kelulusan mahasiswa. Model ini mampu memisahkan dua kelas (Tepat Waktu dan Tidak Tepat Waktu)
            dengan lebih baik dibandingkan algoritma lainnya.
            
            **Alasan SVM RBF Lebih Baik:**
            1. Dapat menangani hubungan non-linear antara fitur dan target
            2. Lebih fleksibel dalam menemukan decision boundary yang kompleks
            3. Cocok untuk dataset dengan pola yang tidak dapat dipisahkan secara linear
            """)
        
        elif acc_svm_linear == best_acc:
            st.success(f"""
            🏆 **PEMENANG: SVM Linear**
            
            SVM Linear mencapai akurasi tertinggi yaitu **{acc_svm_linear:.2%}**
            
            **Perbandingan Selisih Akurasi:**
            - Lebih baik dari Naive Bayes sebesar: **{(acc_svm_linear - acc_nb):.2%}**
            """)
            
            st.info("""
            **Interpretasi Hasil:**
            
            SVM Linear bekerja lebih baik, menunjukkan bahwa pola dalam data kelulusan mahasiswa
            dapat dipisahkan dengan **hyperplane linear**. Ini berarti hubungan antara fitur input
            dan target kelulusan bersifat linear.
            """)
        
        elif acc_nb == best_acc:
            st.success(f"""
            🏆 **PEMENANG: Naive Bayes**
            
            Naive Bayes mencapai akurasi tertinggi yaitu **{acc_nb:.2%}**
            """)
            
            st.info("""
            **Interpretasi Hasil:**
            
            Asumsi independensi fitur pada Naive Bayes ternyata efektif untuk dataset ini.
            Model ini lebih sederhana namun memberikan akurasi yang kompetitif atau bahkan superior
            dibandingkan model yang lebih kompleks.
            """)
