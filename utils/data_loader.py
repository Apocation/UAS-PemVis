"""
========================================
DATA LOADER UTILITY
========================================
Utility untuk membaca file Excel sebagai DataFrame
"""

import pandas as pd  # Library untuk manipulasi data

class DataLoader:
    """
    Kelas untuk membaca file Excel dan mengembalikan data sebagai DataFrame
    """
    
    def load_excel(self, path):
        """
        Membaca file Excel dan mengembalikan sebagai pandas DataFrame
        
        Parameters:
            path (str): Path (lokasi file) Excel yang akan dibaca
                       Contoh: 'data/data_training_kelulusan.xlsx'
        
        Returns:
            DataFrame: Data dari file Excel dalam bentuk DataFrame
                      - Baris: setiap baris adalah satu data/observasi
                      - Kolom: setiap kolom adalah satu variabel/fitur
        """
        return pd.read_excel(path)
