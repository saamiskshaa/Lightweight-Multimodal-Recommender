"""
cold_start_item_experiment.py

Purpose:
- Evaluate recommendation performance for cold-start items
- Remove interactions of selected items from training
- Keep content-only item representations
"""

import numpy as np
import pandas as pd

from data_loader import load_movielens_1m
from evaluation_split import leave_one_out_split
from preprocessing import encode_genres, build_text_features
from alignment import align_metadata_features, align_text_features
from fusion import masked_average_fusion


def compute_cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    E = embeddings.astype(np.float32, copy=False)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    E = E / norms
    return E @ E.T


def evaluate_cold_start(
    train_df,
    test_df,
    movies_df,
    similarity_matrix,
    cold_items,
    top_k=10
):
    """
    Evaluate Recall@K and NDCG@K restricted to cold-start items.
    """

    movie_ids = movies_df["movieId"].values
    movie_to_index = {mid: idx for idx, mid in enumerate(movie_ids)}

    # Build train histories
    train_hist = {}
    for user_id, grp in train_df.groupby("userId"):
        idxs = [
            movie_to_index[mid]
            for mid in grp["movieId"].values
            if mid in movie_to_index
        ]
        if idxs:
            train_hist[user_id] = np.array(idxs, dtype=np.int32)

    recalls, ndcgs = [], []

    for _, row in test_df.iterrows():
        u = int(row["userId"])
        true_mid = int(row["movieId"])

        # Only evaluate cold-start items
        if true_mid not in cold_items:
            continue
        if u not in train_hist:
            continue
        if true_mid not in movie_to_index:
            continue

        hist_idxs = train_hist[u]
        scores = similarity_matrix[hist_idxs].sum(axis=0)
        scores[hist_idxs] = -np.inf

        top_indices = np.argpartition(scores, -top_k)[-top_k:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        rec_movie_ids = movie_ids[top_indices]

        hit = int(true_mid in rec_movie_ids)
        recalls.append(hit)

        if hit:
            rank = int(np.where(rec_movie_ids == true_mid)[0][0]) + 1
            ndcgs.append(1.0 / np.log2(rank + 1))
        else:
            ndcgs.append(0.0)

    return float(np.mean(recalls)), float(np.mean(ndcgs)), len(recalls)


if __name__ == "__main__":
    DATA_PATH = "data/movielens_1m"
    TOP_K = 10
    COLD_START_RATIO = 0.2  # 20% items are cold-start

    # 1) Load + split
    ratings_df, movies_df = load_movielens_1m(DATA_PATH)
    train_df, test_df = leave_one_out_split(ratings_df)

    # 2) Select cold-start items
    rng = np.random.default_rng(seed=42)
    movie_ids = movies_df["movieId"].values
    n_cold = int(len(movie_ids) * COLD_START_RATIO)
    cold_items = set(rng.choice(movie_ids, size=n_cold, replace=False))

    # 3) Remove cold items from training interactions
    train_df_cold = train_df[~train_df["movieId"].isin(cold_items)]

    # 4) Build content embeddings (unchanged pipeline)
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

    similarity_matrix = compute_cosine_similarity_matrix(fused_embeddings)

    # 5) Evaluate only on cold-start test items
    recall, ndcg, n_eval = evaluate_cold_start(
        train_df=train_df_cold,
        test_df=test_df,
        movies_df=movies_df,
        similarity_matrix=similarity_matrix,
        cold_items=cold_items,
        top_k=TOP_K
    )

    print("\n=== Cold-Start Item Evaluation ===")
    print(f"Cold-start item ratio : {COLD_START_RATIO * 100:.0f}%")
    print(f"Evaluated test cases  : {n_eval}")
    print(f"Recall@{TOP_K}        : {recall:.6f}")
    print(f"NDCG@{TOP_K}         : {ndcg:.6f}")
