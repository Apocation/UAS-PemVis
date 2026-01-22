"""
========================================
MODEL NAIVE BAYES
========================================
Implementasi algoritma Naive Bayes untuk klasifikasi kelulusan mahasiswa

Naive Bayes adalah algoritma probabilistik yang menggunakan Teorema Bayes
dan mengasumsikan independensi antar fitur.
"""

from sklearn.naive_bayes import GaussianNB  # Import algoritma Naive Bayes dari sklearn

class NaiveBayesModel:
    """
    Kelas untuk melatih dan melakukan prediksi menggunakan Naive Bayes
    
    Attributes:
        model (GaussianNB): Instance dari model Gaussian Naive Bayes
    """
    
    def __init__(self):
        """
        Inisialisasi model Naive Bayes
        
        GaussianNB mengasumsikan bahwa fitur mengikuti distribusi Gaussian (normal)
        """
        self.model = GaussianNB()
    
    def train(self, X, y):
        """
        Melatih model Naive Bayes dengan data training
        
        Parameters:
            X (array-like): Data input dengan shape (n_samples, n_features)
                           - n_samples: jumlah data training
                           - n_features: jumlah fitur (4: IPK, JenisKelamin, Status, Kelas)
            y (array-like): Label/target dengan shape (n_samples,)
                           - Berisi label: 'Tepat Waktu' atau 'Tidak Tepat Waktu'
        """
        self.model.fit(X, y)
    
    def predict(self, X):
        """
        Melakukan prediksi pada data baru
        
        Parameters:
            X (array-like): Data input untuk diprediksi dengan shape (n_samples, n_features)
        
        Returns:
            array: Prediksi label untuk setiap sample
        """
        return self.model.predict(X)
    
    def evaluate(self, X, y):
        """
        Mengevaluasi akurasi model pada data tertentu
        
        Parameters:
            X (array-like): Data input dengan shape (n_samples, n_features)
            y (array-like): Label sebenarnya dengan shape (n_samples,)
        
        Returns:
            float: Nilai akurasi antara 0 sampai 1
                   - 1.0 = 100% akurat (semua prediksi benar)
                   - 0.0 = 0% akurat (semua prediksi salah)
        """
        return self.model.score(X, y)
