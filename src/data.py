import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def load_data(filepath):
    """Lê o CSV e retorna np.ndarray de shape (n, 2) com [lat, lng]."""
    df = pd.read_csv(filepath)
    if {"lat", "lng"}.issubset(df.columns):
        df = df[["lat", "lng"]]
    else:
        df = df.iloc[:, :2]
    return df.to_numpy(dtype=float)


def prepare_features(points):
    """Normaliza com StandardScaler e retorna (features, scaler)."""
    scaler = StandardScaler()
    features = scaler.fit_transform(points)
    return features, scaler
