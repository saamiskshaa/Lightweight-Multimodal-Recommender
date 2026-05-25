from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT / "data" / "amazon" / "processed"
ARTIFACTS = PROJECT / "data" / "artifacts" / "amazon"

SIM_PATH = ARTIFACTS / "similarity_matrix.npy"
IDS_PATH = ARTIFACTS / "item_ids.npy"

TRAIN_PQ = PROCESSED / "reviews_train.parquet"
TEST_PQ = PROCESSED / "reviews_test.parquet"

K = 10  # evaluate top-10

def main():
    print("Loading artifacts...")
    sim = np.load(SIM_PATH)
    item_ids = np.load(IDS_PATH, allow_pickle=True)

    item_index = {asin: idx for idx, asin in enumerate(item_ids)}

    print("Loading train/test...")
    train = pd.read_parquet(TRAIN_PQ, columns=["reviewerID", "asin"])
    test = pd.read_parquet(TEST_PQ, columns=["reviewerID", "asin"])

    # Build user -> interacted items mapping (train only)
    user_items = train.groupby("reviewerID")["asin"].apply(set).to_dict()

    hits = 0
    total = 0
    ndcg = 0.0

    for _, row in test.iterrows():
        user = row["reviewerID"]
        true_item = row["asin"]

        if user not in user_items:
            continue

        interacted = user_items[user]
        candidate_scores = np.zeros(len(item_ids), dtype=np.float32)

        # score = sum similarity of interacted items
        for asin in interacted:
            if asin in item_index:
                candidate_scores += sim[item_index[asin]]

        # remove already seen items
        for asin in interacted:
            if asin in item_index:
                candidate_scores[item_index[asin]] = -1.0

        # top-K recommendation
        top_k_idx = np.argpartition(candidate_scores, -K)[-K:]
        top_k_idx = top_k_idx[np.argsort(candidate_scores[top_k_idx])[::-1]]
        recommended = item_ids[top_k_idx]

        total += 1
        if true_item in recommended:
            hits += 1
            rank = np.where(recommended == true_item)[0][0] + 1
            ndcg += 1 / np.log2(rank + 1)

    recall_at_k = hits / total
    precision_at_k = recall_at_k / K
    ndcg_at_k = ndcg / total

    print(f"Users evaluated: {total}")
    print(f"Recall@{K}: {recall_at_k:.4f}")
    print(f"Precision@{K}: {precision_at_k:.4f}")
    print(f"NDCG@{K}: {ndcg_at_k:.4f}")

if __name__ == "__main__":
    main()