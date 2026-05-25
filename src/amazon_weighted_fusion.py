from pathlib import Path
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]

TEXT = PROJECT / "data" / "artifacts" / "amazon"
IMG = PROJECT / "data" / "artifacts" / "amazon_image_only"

OUT_BASE = PROJECT / "data" / "artifacts"

text_sim = np.load(TEXT / "similarity_matrix.npy")
img_sim = np.load(IMG / "similarity_matrix.npy")

alphas = [0.3, 0.5, 0.7]

for alpha in alphas:
    fused = alpha * text_sim[:1997,:1997] + (1 - alpha) * img_sim
    out_dir = OUT_BASE / f"amazon_weighted_{alpha}"
    out_dir.mkdir(exist_ok=True)
    np.save(out_dir / "similarity_matrix.npy", fused.astype(np.float32))
    print(f"Saved weighted fusion alpha={alpha}")