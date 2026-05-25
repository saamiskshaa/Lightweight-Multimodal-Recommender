"""
alignment.py

Purpose:
- Project different modality features into a shared embedding space
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def align_text_features(tfidf_matrix, output_dim=64):
    """
    Project high-dimensional text features using PCA.

    Parameters
    ----------
    tfidf_matrix : sparse matrix
        TF-IDF feature matrix.
    output_dim : int
        Target embedding dimension.

    Returns
    -------
    text_aligned : np.ndarray
        Aligned text embeddings.
    """

    pca = PCA(n_components=output_dim, random_state=42)
    text_aligned = pca.fit_transform(tfidf_matrix.toarray())

    return text_aligned


def align_metadata_features(genre_matrix, output_dim=64):
    """
    Project low-dimensional metadata features using a linear projection.

    Parameters
    ----------
    genre_matrix : np.ndarray
        Multi-hot genre matrix.
    output_dim : int
        Target embedding dimension.

    Returns
    -------
    meta_aligned : np.ndarray
        Aligned metadata embeddings.
    """

    rng = np.random.default_rng(seed=42)
    W = rng.normal(
        loc=0.0,
        scale=0.1,
        size=(genre_matrix.shape[1], output_dim)
    )

    meta_aligned = genre_matrix @ W

    return meta_aligned


if __name__ == "__main__":
    from data_loader import load_movielens_1m
    from preprocessing import encode_genres, build_text_features

    DATA_PATH = "data/movielens_1m"

    _, movies_df = load_movielens_1m(DATA_PATH)

    genre_matrix, _ = encode_genres(movies_df)
    tfidf_matrix = build_text_features(movies_df)

    meta_aligned = align_metadata_features(genre_matrix, output_dim=64)
    text_aligned = align_text_features(tfidf_matrix, output_dim=64)

    print("Aligned metadata shape:", meta_aligned.shape)
    print("Aligned text shape    :", text_aligned.shape)
