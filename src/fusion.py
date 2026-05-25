"""
fusion.py

Purpose:
- Combine aligned modality embeddings using masked average fusion
"""

import numpy as np


def masked_average_fusion(embeddings, masks):
    """
    Perform masked average fusion on modality embeddings.

    Parameters
    ----------
    embeddings : list of np.ndarray
        List of modality embeddings (each of shape: items x dim).
    masks : list of np.ndarray
        List of binary masks indicating modality availability (items,).

    Returns
    -------
    fused_embeddings : np.ndarray
        Fused item embeddings.
    """

    fused = np.zeros_like(embeddings[0])
    mask_sum = np.zeros((embeddings[0].shape[0], 1))

    for emb, mask in zip(embeddings, masks):
        fused += emb * mask[:, None]
        mask_sum += mask[:, None]

    # Avoid division by zero
    mask_sum[mask_sum == 0] = 1.0

    fused_embeddings = fused / mask_sum

    return fused_embeddings


if __name__ == "__main__":
    from data_loader import load_movielens_1m
    from preprocessing import encode_genres, build_text_features
    from alignment import align_metadata_features, align_text_features

    DATA_PATH = "data/movielens_1m"

    _, movies_df = load_movielens_1m(DATA_PATH)

    genre_matrix, _ = encode_genres(movies_df)
    tfidf_matrix = build_text_features(movies_df)

    meta_aligned = align_metadata_features(genre_matrix, output_dim=64)
    text_aligned = align_text_features(tfidf_matrix, output_dim=64)

    # For MovieLens, both modalities are available
    meta_mask = np.ones(meta_aligned.shape[0])
    text_mask = np.ones(text_aligned.shape[0])

    fused_embeddings = masked_average_fusion(
        embeddings=[meta_aligned, text_aligned],
        masks=[meta_mask, text_mask]
    )

    print("Fused embedding shape:", fused_embeddings.shape)
