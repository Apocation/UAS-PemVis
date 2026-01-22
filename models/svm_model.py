"""
========================================
MODEL SUPPORT VECTOR MACHINE (SVM)
========================================
Implementasi algoritma SVM untuk klasifikasi kelulusan mahasiswa

SVM adalah algoritma supervised learning yang mencari hyperplane optimal
untuk memisahkan data dari dua kelas berbeda.
"""

from sklearn.svm import SVC  # Import algoritma SVM dari sklearn

class SVMModel:
    """
    Kelas untuk melatih dan melakukan prediksi menggunakan Support Vector Machine
    
    Attributes:
        model (SVC): Instance dari model Support Vector Classifier dengan kernel linear
    """
    
    def __init__(self):
        """
        Inisialisasi model SVM dengan kernel linear
        
        Parameters kernel:
            'linear': Mencari hyperplane linear untuk memisahkan dua kelas
                      Cocok untuk data yang dapat dipisahkan secara linear
        """
        self.model = SVC(kernel="linear")
    
    def train(self, X, y):
        """
        Melatih model SVM dengan data training
        
        Parameters:
            X (array-like): Data input dengan shape (n_samples, n_features)
                           - n_samples: jumlah data training
                           - n_features: jumlah fitur (4: IPK, JenisKelamin, Status, Kelas)
                           - Data harus sudah di-scale sebelum masuk ke method ini
            y (array-like): Label/target dengan shape (n_samples,)
                           - Berisi label: 'Tepat Waktu' atau 'Tidak Tepat Waktu'
        """
        self.model.fit(X, y)
    
    def predict(self, X):
        """
        Melakukan prediksi pada data baru
        
        Parameters:
            X (array-like): Data input untuk diprediksi dengan shape (n_samples, n_features)
                           - Data harus sudah di-scale dengan scaler yang sama saat training
        
        Returns:
            array: Prediksi label untuk setiap sample
        """
        return self.model.predict(X)
    
    def evaluate(self, X, y):
        """
        Mengevaluasi akurasi model pada data tertentu
        
        Parameters:
            X (array-like): Data input dengan shape (n_samples, n_features)
                           - Data harus sudah di-scale dengan scaler yang sama saat training
            y (array-like): Label sebenarnya dengan shape (n_samples,)
        
        Returns:
            float: Nilai akurasi antara 0 sampai 1
                   - 1.0 = 100% akurat (semua prediksi benar)
                   - 0.0 = 0% akurat (semua prediksi salah)
        """
        return self.model.score(X, y)
