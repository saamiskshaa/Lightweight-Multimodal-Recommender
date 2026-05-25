import gzip
import json
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "amazon" / "raw"
PROCESSED = PROJECT / "data" / "amazon" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

REVIEWS_GZ = RAW / "Electronics_5.json.gz"
META_GZ = RAW / "meta_Electronics.json.gz"

def read_jsonl_gz(path: Path, limit: int | None = None):
    """Read a .json.gz file where each line is a JSON object."""
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            rows.append(json.loads(line))
    return pd.DataFrame(rows)

def build_item_text(meta_row: dict) -> str:
    parts = []
    # title/brand are usually strings
    for k in ("title", "brand"):
        v = meta_row.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())

    # description/feature/category can be list or string
    for k in ("feature", "category", "description"):
        v = meta_row.get(k)
        if isinstance(v, list):
            parts.extend([str(x).strip() for x in v if str(x).strip()])
        elif isinstance(v, str) and v.strip():
            parts.append(v.strip())

    return " ".join(parts)

def main():
    # For first run, use limits so it finishes quickly.
    # Later we can set these to None for full dataset.
    REVIEW_LIMIT = 500_000
    META_LIMIT = 300_000

    print("Loading reviews...")
    reviews = read_jsonl_gz(REVIEWS_GZ, limit=REVIEW_LIMIT)

    keep_r = [c for c in ["reviewerID", "asin", "overall", "unixReviewTime", "reviewText", "summary"] if c in reviews.columns]
    reviews = reviews[keep_r].copy()
    reviews["reviewText"] = reviews.get("reviewText", "").fillna("")
    reviews["summary"] = reviews.get("summary", "").fillna("")

    print("Loading metadata...")
    meta = read_jsonl_gz(META_GZ, limit=META_LIMIT)

    keep_m = [c for c in ["asin", "title", "description", "feature", "category", "brand", "imageURLHighRes", "imageURL"] if c in meta.columns]
    meta = meta[keep_m].copy()

    # Choose best available image field
    if "imageURLHighRes" in meta.columns:
        meta["image_urls"] = meta["imageURLHighRes"]
    elif "imageURL" in meta.columns:
        meta["image_urls"] = meta["imageURL"]
    else:
        meta["image_urls"] = [[] for _ in range(len(meta))]

    # Build unified text per item (for TF-IDF/FastText)
    meta["item_text"] = meta.apply(lambda r: build_item_text(r.to_dict()), axis=1)

    # Save processed files
    reviews_out = PROCESSED / "reviews_interim.parquet"
    meta_out = PROCESSED / "meta_interim.parquet"

    reviews.to_parquet(reviews_out, index=False)
    meta.to_parquet(meta_out, index=False)

    print(f"Saved {reviews_out} | rows={len(reviews)} | cols={list(reviews.columns)}")
    print(f"Saved {meta_out} | rows={len(meta)} | cols={list(meta.columns)}")

if __name__ == "__main__":
    main()