from sklearn.cluster import KMeans


def train_model(features, n_clusters=5, random_state=42):
    """Treina e retorna o modelo KMeans."""
    model = KMeans(n_clusters=n_clusters, random_state=random_state)
    model.fit(features)
    return model
