from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

PROJECT = Path(__file__).resolve().parents[1]
IMG_ART = PROJECT / "data" / "artifacts" / "amazon_images"

IMG_IDS = IMG_ART / "image_item_ids.npy"
IMG_EMB = IMG_ART / "image_embeddings.npy"

OUT_DIR = PROJECT / "data" / "artifacts" / "amazon_image_only"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_IDS = OUT_DIR / "item_ids.npy"
OUT_SIM = OUT_DIR / "similarity_matrix.npy"

def main():
    print("Loading image embeddings...")
    item_ids = np.load(IMG_IDS, allow_pickle=True)
    emb = np.load(IMG_EMB).astype(np.float32)

    print("Normalizing image embeddings...")
    emb = normalize(emb)

    print("Computing cosine similarity...")
    sim = cosine_similarity(emb).astype(np.float32)

    np.save(OUT_IDS, item_ids, allow_pickle=True)
    np.save(OUT_SIM, sim)

    print("Saved:", OUT_IDS, "len:", len(item_ids))
    print("Saved:", OUT_SIM, "shape:", sim.shape)

if __name__ == "__main__":
    main()
    