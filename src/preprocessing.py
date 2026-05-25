"""
preprocessing.py

Purpose:
- Encode item metadata (genres) as multi-hot vectors
- Build text proxy using movie titles + genres
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def encode_genres(movies_df):
    """
    Encode movie genres using multi-hot encoding.

    Parameters
    ----------
    movies_df : pd.DataFrame
        Movie metadata dataframe.

    Returns
    -------
    genre_matrix : np.ndarray
        Multi-hot encoded genre matrix.
    genre_list : list
        List of unique genres.
    """

    # Split genres
    movies_df["genre_list"] = movies_df["genres"].apply(lambda x: x.split("|"))

    # Collect unique genres
    all_genres = sorted(
        set(genre for sublist in movies_df["genre_list"] for genre in sublist)
    )

    genre_to_idx = {genre: idx for idx, genre in enumerate(all_genres)}

    genre_matrix = np.zeros((len(movies_df), len(all_genres)))

    for i, genres in enumerate(movies_df["genre_list"]):
        for g in genres:
            genre_matrix[i, genre_to_idx[g]] = 1

    return genre_matrix, all_genres


def build_text_features(movies_df, max_features=5000):
    """
    Build TF-IDF features from movie titles and genres.

    Parameters
    ----------
    movies_df : pd.DataFrame
        Movie metadata dataframe.
    max_features : int
        Maximum number of TF-IDF features.

    Returns
    -------
    tfidf_matrix : scipy sparse matrix
        TF-IDF encoded text features.
    """

    text_corpus = (
        movies_df["title"] + " " + movies_df["genres"].str.replace("|", " ", regex=False)
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=max_features
    )

    tfidf_matrix = vectorizer.fit_transform(text_corpus)

    return tfidf_matrix


if __name__ == "__main__":
    from data_loader import load_movielens_1m

    DATA_PATH = "data/movielens_1m"

    _, movies_df = load_movielens_1m(DATA_PATH)

    genre_matrix, genre_list = encode_genres(movies_df)
    tfidf_matrix = build_text_features(movies_df)

    print("Metadata (genre) matrix shape:", genre_matrix.shape)
    print("Text (TF-IDF) matrix shape :", tfidf_matrix.shape)
