from pathlib import Path
import time
import requests
import pandas as pd
from tqdm import tqdm

PROJECT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT / "data" / "amazon" / "processed" / "image_list.csv"
IMG_DIR = PROJECT / "data" / "amazon" / "raw" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

MAX_IMAGES = 2000
TIMEOUT = 15

def safe_name(asin: str) -> str:
    return asin.strip().replace("/", "_")

def main():
    df = pd.read_csv(CSV_PATH)
    df = df.head(MAX_IMAGES)

    ok = 0
    fail = 0

    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})

    for _, row in tqdm(df.iterrows(), total=len(df)):
        asin = str(row["asin"])
        url = str(row["image_url"])
        out_path = IMG_DIR / f"{safe_name(asin)}.jpg"

        if out_path.exists() and out_path.stat().st_size > 0:
            ok += 1
            continue

        try:
            r = session.get(url, timeout=TIMEOUT)
            if r.status_code == 200 and r.content:
                out_path.write_bytes(r.content)
                ok += 1
            else:
                fail += 1
        except Exception:
            fail += 1

        time.sleep(0.05)  # be polite to servers

    print("Download complete.")
    print("Saved images:", ok)
    print("Failed:", fail)
    print("Folder:", IMG_DIR)

if __name__ == "__main__":
    main()