import gzip
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "amazon" / "raw"
PROCESSED = PROJECT / "data" / "amazon" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

META_GZ = RAW / "meta_Electronics.json.gz"
OUT_PARQUET = PROCESSED / "meta.parquet"

# Keep only what we need for multimodal content
KEEP = ["asin", "title", "brand", "category", "feature", "description", "imageURLHighRes", "imageURL"]

def normalize_list(x):
    """Ensure list-like fields become a list of strings."""
    if x is None:
        return []
    if isinstance(x, list):
        return [str(v) for v in x if str(v).strip()]
    if isinstance(x, str) and x.strip():
        return [x.strip()]
    return []

def build_item_text(row: dict) -> str:
    parts = []
    for k in ("title", "brand"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            parts.append(v.strip())

    for k in ("category", "feature", "description"):
        parts.extend(normalize_list(row.get(k)))

    # Keep it lightweight (avoid gigantic strings)
    text = " ".join(parts)
    return text[:5000]  # hard cap

def pick_images(row: dict):
    hi = row.get("imageURLHighRes")
    lo = row.get("imageURL")
    imgs = normalize_list(hi) if hi else normalize_list(lo)
    return imgs[:5]  # cap to 5 URLs per item

def main():
    chunk_size = 25_000
    max_rows = 300_000  # first run limit; later set to None for full
    rows = []
    written = 0
    writer = None

    print(f"Reading: {META_GZ.name}")
    with gzip.open(META_GZ, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)

            row = {k: obj.get(k, None) for k in KEEP}
            row["asin"] = row.get("asin") or None

            # Derived fields
            row["image_urls"] = pick_images(row)
            row["item_text"] = build_item_text(row)

            rows.append(row)

            if len(rows) >= chunk_size:
                df = pd.DataFrame(rows)
                table = pa.Table.from_pandas(df, preserve_index=False)

                if writer is None:
                    writer = pq.ParquetWriter(str(OUT_PARQUET), table.schema, compression="snappy")
                writer.write_table(table)

                written += len(rows)
                print(f"Wrote {written:,} rows...")
                rows = []

                if max_rows is not None and written >= max_rows:
                    break

        if rows:
            df = pd.DataFrame(rows)
            table = pa.Table.from_pandas(df, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(str(OUT_PARQUET), table.schema, compression="snappy")
            writer.write_table(table)
            written += len(rows)

    if writer is not None:
        writer.close()

    print(f"Done. Saved: {OUT_PARQUET} | rows={written:,}")

if __name__ == "__main__":
    main()