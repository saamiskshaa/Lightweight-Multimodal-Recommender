"""
knn_recommender.py

Purpose:
- Generate item-item recommendations using cosine similarity
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def compute_item_similarity(item_embeddings):
    """
    Compute item-item cosine similarity matrix.

    Parameters
    ----------
    item_embeddings : np.ndarray
        Final item embeddings (items x dim).

    Returns
    -------
    similarity_matrix : np.ndarray
        Item-item similarity matrix.
    """

    similarity_matrix = cosine_similarity(item_embeddings)
    return similarity_matrix


def recommend_items_for_user(user_id, ratings_df, movies_df, similarity_matrix, top_k=10):
    """
    Recommend items for a user based on item-item similarity.

    Parameters
    ----------
    user_id : int
        Target user ID.
    ratings_df : pd.DataFrame
        User-item interaction data.
    movies_df : pd.DataFrame
        Movie metadata dataframe.
    similarity_matrix : np.ndarray
        Item-item similarity matrix.
    top_k : int
        Number of items to recommend.

    Returns
    -------
    recommendations : list
        List of recommended movieIds.
    """

    # Build consistent item index mapping
    movie_ids = movies_df["movieId"].values
    movie_to_index = {mid: idx for idx, mid in enumerate(movie_ids)}

    # User interaction history mapped to embedding indices
    user_history = ratings_df[ratings_df["userId"] == user_id]["movieId"].values
    user_indices = [
        movie_to_index[mid] for mid in user_history if mid in movie_to_index
    ]

    scores = np.zeros(len(movie_ids))

    for idx in user_indices:
        scores += similarity_matrix[idx]

    # Do not recommend already seen items
    scores[user_indices] = -np.inf

    top_indices = np.argsort(scores)[-top_k:][::-1]
    recommended_movie_ids = movie_ids[top_indices]

    return recommended_movie_ids

if __name__ == "__main__":
    import pandas as pd
    from data_loader import load_movielens_1m
    from preprocessing import encode_genres, build_text_features
    from alignment import align_metadata_features, align_text_features
    from fusion import masked_average_fusion

    DATA_PATH = "data/movielens_1m"

    # Load data
    ratings_df, movies_df = load_movielens_1m(DATA_PATH)

    # Build item representations
    genre_matrix, _ = encode_genres(movies_df)
    tfidf_matrix = build_text_features(movies_df)

    meta_aligned = align_metadata_features(genre_matrix, output_dim=64)
    text_aligned = align_text_features(tfidf_matrix, output_dim=64)

    meta_mask = np.ones(meta_aligned.shape[0])
    text_mask = np.ones(text_aligned.shape[0])

    fused_embeddings = masked_average_fusion(
        embeddings=[meta_aligned, text_aligned],
        masks=[meta_mask, text_mask]
    )

    # Compute similarity
    similarity_matrix = compute_item_similarity(fused_embeddings)

    # Pick an example user
    example_user = ratings_df["userId"].iloc[0]

    # Generate recommendations
    recs = recommend_items_for_user(
        example_user,
        ratings_df,
        movies_df,
        similarity_matrix,
        top_k=10
    )

    print("Recommended movie IDs:", recs)
