from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

PROJECT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT / "data" / "amazon" / "processed"
ARTIFACTS = PROJECT / "data" / "artifacts" / "amazon"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

ITEMS_PQ = PROCESSED / "items.parquet"

OUT_IDS = ARTIFACTS / "item_ids.npy"
OUT_EMB = ARTIFACTS / "item_embeddings.npy"
OUT_SIM = ARTIFACTS / "similarity_matrix.npy"

def main():
    items = pd.read_parquet(ITEMS_PQ, columns=["asin", "item_text"]).copy()
    items["item_text"] = items["item_text"].fillna("").astype(str)

    item_ids = items["asin"].to_numpy()

    # Lightweight TF-IDF settings (CPU-friendly)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        min_df=2,
        max_df=0.9,
        ngram_range=(1, 2),
        max_features=50_000
    )

    print("Fitting TF-IDF...")
    X = vectorizer.fit_transform(items["item_text"])  # sparse matrix

    # Normalize so cosine similarity is stable
    X = normalize(X)

    print("Saving embeddings (sparse -> dense float32)...")
    # For kNN/cosine you can keep sparse, but to match your existing pipeline we save dense
    # If memory becomes heavy later, we will switch to sparse saving.
    X_dense = X.astype(np.float32).toarray()

    print("Computing cosine similarity...")
    sim = cosine_similarity(X_dense).astype(np.float32)

    np.save(OUT_IDS, item_ids)
    np.save(OUT_EMB, X_dense)
    np.save(OUT_SIM, sim)

    print("Saved:", OUT_IDS)
    print("Saved:", OUT_EMB, "shape:", X_dense.shape)
    print("Saved:", OUT_SIM, "shape:", sim.shape)

if __name__ == "__main__":
    main()