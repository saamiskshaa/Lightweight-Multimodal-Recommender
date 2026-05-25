from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT / "data" / "amazon" / "processed"

REVIEWS_PQ = PROCESSED / "reviews.parquet"
META_PQ = PROCESSED / "meta.parquet"
OUT_ITEMS = PROCESSED / "items.parquet"

def main():
    print("Loading reviews.parquet ...")
    reviews = pd.read_parquet(REVIEWS_PQ, columns=["asin", "overall"])
    reviews = reviews.dropna(subset=["asin"])

    # Items that actually appear in our review subset
    asins_in_reviews = pd.Series(reviews["asin"].unique(), name="asin")
    print("Unique asins in reviews:", len(asins_in_reviews))

    print("Loading meta.parquet ...")
    meta = pd.read_parquet(META_PQ, columns=["asin", "item_text", "image_urls", "title", "brand"])

    # Keep only meta entries for items that appear in reviews
    items = meta.merge(asins_in_reviews.to_frame(), on="asin", how="inner")

    # Clean: drop empty text items (we need content)
    items["item_text"] = items["item_text"].fillna("").astype(str)
    items = items[items["item_text"].str.len() > 0].copy()

    # Deduplicate asin (keep first)
    items = items.drop_duplicates(subset=["asin"])

    items.to_parquet(OUT_ITEMS, index=False)

    print("Saved:", OUT_ITEMS)
    print("Items rows:", len(items))
    print("Columns:", list(items.columns))

if __name__ == "__main__":
    main()