from pathlib import Path
import pandas as pd
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
PROCESSED = PROJECT / "data" / "amazon" / "processed"
OUT = PROCESSED / "image_list.csv"

ITEMS_PQ = PROCESSED / "items.parquet"

def first_image(x):
    if isinstance(x, (list, np.ndarray)) and len(x) > 0:
        return str(x[0])
    return ""

def main():
    items = pd.read_parquet(ITEMS_PQ, columns=["asin", "image_urls"])
    items["image_url"] = items["image_urls"].apply(first_image)
    out = items[items["image_url"] != ""][["asin", "image_url"]].copy()

    out.to_csv(OUT, index=False)
    print("Saved:", OUT)
    print("Items with an image:", len(out))

if __name__ == "__main__":
    main()