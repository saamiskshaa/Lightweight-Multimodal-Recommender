from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

PROJECT = Path(__file__).resolve().parents[1]
IMG_DIR = PROJECT / "data" / "amazon" / "raw" / "images"
OUT_DIR = PROJECT / "data" / "artifacts" / "amazon_images"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_IDS = OUT_DIR / "image_item_ids.npy"
OUT_EMB = OUT_DIR / "image_embeddings.npy"

def load_image(path: Path, size=(224, 224)):
    img = Image.open(path).convert("RGB").resize(size)
    arr = np.asarray(img, dtype=np.float32)
    return arr

def main():
    # CPU-only friendly
    tf.config.set_visible_devices([], "GPU")

    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
        pooling="avg",
    )

    files = sorted([p for p in IMG_DIR.glob("*.jpg") if p.stat().st_size > 0])
    print("Images found:", len(files))

    batch_size = 64
    ids = []
    embs = []

    for i in range(0, len(files), batch_size):
        batch = files[i:i+batch_size]
        x = np.stack([load_image(p) for p in batch], axis=0)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

        y = base(x, training=False).numpy().astype(np.float32)  # (B, 1280)

        ids.extend([p.stem for p in batch])  # asin from filename
        embs.append(y)

        if (i // batch_size) % 10 == 0:
            print(f"Processed {min(i+batch_size, len(files))}/{len(files)}")

    embs = np.vstack(embs)
    ids = np.array(ids, dtype=object)

    np.save(OUT_IDS, ids, allow_pickle=True)
    np.save(OUT_EMB, embs)

    print("Saved:", OUT_IDS, "len:", len(ids))
    print("Saved:", OUT_EMB, "shape:", embs.shape)

if __name__ == "__main__":
    main()