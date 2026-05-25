"""
evaluation_metrics.py

Purpose:
- Compute Recall@K and NDCG@K for recommender evaluation
"""

import numpy as np


def recall_at_k(recommended_items, true_item):
    """
    Compute Recall@K for a single user.
    """
    return int(true_item in recommended_items)


def ndcg_at_k(recommended_items, true_item):
    """
    Compute NDCG@K for a single user.
    """
    if true_item not in recommended_items:
        return 0.0

    rank = np.where(recommended_items == true_item)[0][0] + 1
    return 1.0 / np.log2(rank + 1)


def evaluate_model(
    train_df,
    test_df,
    movies_df,
    similarity_matrix,
    top_k=10
):
    """
    Evaluate recommender using Recall@K and NDCG@K.
    """

    movie_ids = movies_df["movieId"].values
    movie_to_index = {mid: idx for idx, mid in enumerate(movie_ids)}

    recall_scores = []
    ndcg_scores = []

    for _, row in test_df.iterrows():
        user_id = row["userId"]
        true_item = row["movieId"]

        # User history from training data
        user_history = train_df[train_df["userId"] == user_id]["movieId"].values
        user_indices = [
            movie_to_index[mid]
            for mid in user_history
            if mid in movie_to_index
        ]

        if not user_indices:
            continue

        scores = np.zeros(len(movie_ids))
        for idx in user_indices:
            scores += similarity_matrix[idx]

        scores[user_indices] = -np.inf

        top_indices = np.argsort(scores)[-top_k:][::-1]
        recommended_items = movie_ids[top_indices]

        recall_scores.append(recall_at_k(recommended_items, true_item))
        ndcg_scores.append(ndcg_at_k(recommended_items, true_item))

    return np.mean(recall_scores), np.mean(ndcg_scores)


if __name__ == "__main__":
    from data_loader import load_movielens_1m
    from preprocessing import encode_genres, build_text_features
    from alignment import align_metadata_features, align_text_features
    from fusion import masked_average_fusion
    from knn_recommender import compute_item_similarity
    from evaluation_split import leave_one_out_split

    DATA_PATH = "data/movielens_1m"

    ratings_df, movies_df = load_movielens_1m(DATA_PATH)
    train_df, test_df = leave_one_out_split(ratings_df)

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

    similarity_matrix = compute_item_similarity(fused_embeddings)

    recall, ndcg = evaluate_model(
        train_df,
        test_df,
        movies_df,
        similarity_matrix,
        top_k=10
    )

    print("Recall@10:", recall)
    print("NDCG@10 :", ndcg)
