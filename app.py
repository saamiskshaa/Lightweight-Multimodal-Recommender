import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path

# -----------------------------
# MovieLens Imports
# -----------------------------
import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.data_loader import load_movielens_1m
from src.preprocessing import encode_genres, build_text_features
from src.alignment import align_metadata_features, align_text_features
from src.fusion import masked_average_fusion
from src.knn_recommender import recommend_items_for_user

# -----------------------------
# Paths
# -----------------------------
PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
FIGURES = RESULTS / "figures"
PROCESSED = PROJECT / "data" / "amazon" / "processed"
ART = PROJECT / "data" / "artifacts"
IMG_DIR = PROJECT / "data" / "amazon" / "raw" / "images"

CSV_PATH = RESULTS / "amazon_all_results_combined.csv"
ITEMS_PQ = PROCESSED / "items.parquet"

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(page_title="Multimodal Recommender Demo", layout="wide")
st.title("Lightweight Multimodal Recommender System")
st.caption("Amazon Electronics | Cold-Start & Missing-Modality | CPU-Friendly (Precomputed Artifacts)")

# -----------------------------
# Load results (cached)
# -----------------------------
@st.cache_data
def load_results():
    return pd.read_csv(CSV_PATH)

df = load_results()

# -----------------------------
# Load item metadata (cached)
# -----------------------------
@st.cache_data
def load_items():
    cols = ["asin", "title", "brand"]
    items = pd.read_parquet(ITEMS_PQ, columns=cols).copy()
    items["title"] = items["title"].fillna("").astype(str)
    items["brand"] = items["brand"].fillna("").astype(str)
    return items

items_df = load_items()

# -----------------------------
# Helpers: load ids + similarity matrices (cached)
# -----------------------------
@st.cache_data
def load_ids(path: Path):
    return np.load(path, allow_pickle=True)

@st.cache_resource
def load_sim(path: Path):
    return np.load(path).astype(np.float32)

def get_model_options():
    return {
        # subset-based models (1997 items order = amazon_image_only/item_ids.npy)
        "Image-only (MobileNetV2)": {
            "ids": ART / "amazon_image_only" / "item_ids.npy",
            "sim": ART / "amazon_image_only" / "similarity_matrix.npy",
        },
        "Text-only (SVD256, subset-aligned)": {
            "ids": ART / "amazon_text_subset" / "item_ids.npy",
            "sim": ART / "amazon_text_subset" / "similarity_matrix.npy",
        },
        "Early Fusion (Concat512)": {
            "ids": ART / "amazon_fused" / "item_ids.npy",
            "sim": ART / "amazon_fused" / "similarity_matrix.npy",
        },
        "Weighted Late Fusion (alpha=0.3)": {
            "ids": ART / "amazon_image_only" / "item_ids.npy",
            "sim": ART / "amazon_weighted_aligned_0.3" / "similarity_matrix.npy",
        },
        "Weighted Late Fusion (alpha=0.5)": {
            "ids": ART / "amazon_image_only" / "item_ids.npy",
            "sim": ART / "amazon_weighted_aligned_0.5" / "similarity_matrix.npy",
        },
        "Weighted Late Fusion (alpha=0.7)": {
            "ids": ART / "amazon_image_only" / "item_ids.npy",
            "sim": ART / "amazon_weighted_aligned_0.7" / "similarity_matrix.npy",
        },
    }

MODEL_OPTS = get_model_options()

# -----------------------------
# Tabs
# -----------------------------
tab_results, tab_recs, tab_movielens = st.tabs(
    ["📊 Amazon Results", "🔎 Amazon Recommender", "🎬 MovieLens Demo"]
)

# =========================================================
# TAB 1: RESULTS DASHBOARD
# =========================================================
with tab_results:
    st.subheader("Evaluation Metrics (Recall@10, Precision@10, NDCG@10)")

    col1, col2, col3 = st.columns(3)
    with col1:
        setting = st.selectbox("Dataset Setting", sorted(df["setting"].unique()))
    with col2:
        scenario = st.selectbox("Scenario", sorted(df[df["setting"] == setting]["scenario"].unique()))
    with col3:
        metric = st.selectbox("Metric", ["recall", "ndcg", "precision"])

    filtered = df[(df["setting"] == setting) & (df["scenario"] == scenario)].copy()
    st.dataframe(filtered[["model", "recall", "precision", "ndcg"]], use_container_width=True)

    st.subheader("Charts")

    # Chart logic: show charts matching the selection
    if setting == "subset_1997" and scenario == "normal":
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(FIGURES / "plot1_subset_modality_comparison_recall.png"))
        with c2:
            st.image(str(FIGURES / "plot4_weighted_fusion_recall_curve.png"))
        st.image(str(FIGURES / "plot5_weighted_fusion_ndcg_curve.png"))

    elif setting == "subset_1997" and "cold_start" in scenario:
        st.image(str(FIGURES / "plot2_subset_coldstart_recall.png"))

    elif setting == "full_11958":
        st.image(str(FIGURES / "plot3_full_textonly_degradation_recall.png"))
        st.info("Full setting chart summarizes degradation across scenarios for the text-only baseline.")

    st.markdown("---")
    st.subheader("Quick Interpretation")
    if "cold" in scenario:
        st.write("Cold-start evaluation: items are removed from training to simulate new items with no interactions.")
    elif "missing" in scenario:
        st.write("Missing-modality evaluation: a portion of item text is blanked to simulate incomplete item content.")
    else:
        st.write("Normal evaluation on held-out interactions using content-based similarity ranking.")

    st.markdown("---")
    st.subheader("Lightweight Design Summary")
    st.write(
        "- Text: TF-IDF (50k) → TruncatedSVD (256D)\n"
        "- Image: MobileNetV2 (1280D) → PCA (256D)\n"
        "- Fusion: 512D concat OR weighted late fusion\n"
        "- CPU-only inference using precomputed similarity matrices"
    )

# =========================================================
# TAB 2: RECOMMENDATION EXPLORER (Item-to-Item)
# =========================================================
with tab_recs:
    st.subheader("Item-to-Item Recommendations (Content Similarity)")
    st.caption("Select a model and an item; the app retrieves the Top-K most similar items from the precomputed similarity matrix.")

    model_name = st.selectbox("Select Model", list(MODEL_OPTS.keys()))
    top_k = st.slider("Top-K Similar Items", 5, 25, 10)

    ids_path = MODEL_OPTS[model_name]["ids"]
    sim_path = MODEL_OPTS[model_name]["sim"]

    item_ids = load_ids(ids_path)
    sim = load_sim(sim_path)

    # Build UI list using titles where available (restricted to subset)
    subset_items = items_df[items_df["asin"].isin(set(item_ids))].copy()
    subset_items["label"] = subset_items["asin"] + " | " + subset_items["title"].str.slice(0, 80)
    subset_items = subset_items.sort_values("title")
    label_to_asin = dict(zip(subset_items["label"], subset_items["asin"]))

    selected_label = st.selectbox("Choose an item", subset_items["label"].tolist())
    query_asin = label_to_asin[selected_label]

    # Recommend
    idx_map = {a: i for i, a in enumerate(item_ids)}
    q_idx = idx_map[query_asin]

    scores = sim[q_idx].copy()
    scores[q_idx] = -1.0  # exclude self

    top_idx = np.argpartition(scores, -top_k)[-top_k:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
    rec_asins = item_ids[top_idx]

    rec_df = items_df[items_df["asin"].isin(rec_asins)].copy()
    rec_df["score"] = [float(scores[idx_map[a]]) for a in rec_df["asin"]]
    rec_df = rec_df.sort_values("score", ascending=False)

    st.markdown("### Query Item")
    q_row = items_df[items_df["asin"] == query_asin].head(1)
    if not q_row.empty:
        q_title = q_row.iloc[0]["title"]
        q_brand = q_row.iloc[0]["brand"]
        q_img = IMG_DIR / f"{query_asin}.jpg"

        c1, c2 = st.columns([1, 4])
        with c1:
            if q_img.exists():
                st.image(str(q_img), use_column_width=True)
            else:
                st.write("No image")
        with c2:
            st.markdown(f"**{q_title}**")
            st.write(f"ASIN: {query_asin}")
            st.write(f"Brand: {q_brand}")

    st.markdown("---")
    st.markdown("### Similar Items (with images)")

    # Display as cards (image + text)
    for _, row in rec_df.iterrows():
        c1, c2 = st.columns([1, 4])
        img_path = IMG_DIR / f"{row['asin']}.jpg"

        with c1:
            if img_path.exists():
                st.image(str(img_path), use_column_width=True)
            else:
                st.write("No image")

        with c2:
            st.markdown(f"**{row['title']}**")
            st.write(f"ASIN: {row['asin']}")
            st.write(f"Brand: {row['brand']}")
            st.write(f"Similarity score: {row['score']:.4f}")
            st.markdown("---")

    st.caption("Note: This is item-to-item similarity using precomputed matrices (fast, CPU-friendly).")

# =========================================================
# TAB 3: MOVIELENS DEMO
# =========================================================
with tab_movielens:
    st.header("🎬 MovieLens 1M Demonstration")
    st.caption("Lightweight metadata + text fusion | Cold-start & Missing-modality")

    # -------------------------------
    # Load base data (cached)
    # -------------------------------
    @st.cache_data
    def load_base_data():
        ratings_df, movies_df = load_movielens_1m("data/movielens_1m")
        return ratings_df, movies_df

    ratings_df, movies_df = load_base_data()

    # -------------------------------
    # Build modality embeddings
    # -------------------------------
    @st.cache_data
    def build_modality_embeddings():
        genre_matrix, _ = encode_genres(movies_df)
        tfidf_matrix = build_text_features(movies_df)

        meta_aligned = align_metadata_features(genre_matrix, output_dim=64)
        text_aligned = align_text_features(tfidf_matrix, output_dim=64)

        return meta_aligned, text_aligned

    meta_aligned, text_aligned = build_modality_embeddings()

    # -------------------------------
    # Similarity computation
    # -------------------------------
    def compute_similarity(item_embeddings):
        norms = np.linalg.norm(item_embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        item_embeddings = item_embeddings / norms
        return item_embeddings @ item_embeddings.T

    # -------------------------------
    # Sidebar controls
    # -------------------------------
    user_type = st.radio(
        "User Type",
        ["Existing User", "New User (Cold-Start)"]
    )

    st.subheader("Available Modalities")
    use_text = st.checkbox("Use Text", value=True)
    use_meta = st.checkbox("Use Metadata", value=True)

    top_k = st.slider("Top-K Recommendations", 5, 20, 10)

    embeddings = []
    masks = []

    if use_meta:
        embeddings.append(meta_aligned)
        masks.append(np.ones(meta_aligned.shape[0]))

    if use_text:
        embeddings.append(text_aligned)
        masks.append(np.ones(text_aligned.shape[0]))

    if not embeddings:
        st.error("Select at least one modality.")
        st.stop()

    fused_embeddings = masked_average_fusion(
        embeddings=embeddings,
        masks=masks
    )

    similarity_matrix = compute_similarity(fused_embeddings)

    # -------------------------------
    # Existing User Flow
    # -------------------------------
    if user_type == "Existing User":
        user_ids = ratings_df["userId"].unique()
        selected_user = st.selectbox("Select User", user_ids)

        rec_ids = recommend_items_for_user(
            user_id=selected_user,
            ratings_df=ratings_df,
            movies_df=movies_df,
            similarity_matrix=similarity_matrix,
            top_k=top_k
        )

        rec_movies = movies_df[movies_df["movieId"].isin(rec_ids)]

        st.markdown("### Recommended Movies")
        for _, row in rec_movies.iterrows():
            st.markdown(f"- **{row['title']}**  \nGenres: {row['genres']}")

    # -------------------------------
    # Cold-start Flow
    # -------------------------------
    else:
        st.markdown("### Cold-Start Recommendation")

        all_genres = sorted(
            {g for gs in movies_df["genres"] for g in gs.split("|")}
        )

        selected_genres = st.multiselect(
            "Select Preferred Genres",
            all_genres
        )

        if st.button("Get Recommendations"):
            mask = movies_df["genres"].apply(
                lambda g: any(gen in g for gen in selected_genres)
            )

            candidates = movies_df[mask]
            if candidates.empty:
                st.warning("No matching genres. Showing random movies.")
                candidates = movies_df.sample(top_k)

            idxs = candidates.index.values
            user_embedding = fused_embeddings[idxs].mean(axis=0)

            norms = np.linalg.norm(fused_embeddings, axis=1)
            norms[norms == 0] = 1.0
            scores = (fused_embeddings @ user_embedding) / norms

            top_indices = np.argsort(scores)[-top_k:][::-1]
            rec_movies = movies_df.iloc[top_indices]

            for _, row in rec_movies.iterrows():
                st.markdown(f"- **{row['title']}**  \nGenres: {row['genres']}")

    st.markdown("---")
    st.caption("MovieLens: Lightweight aligned fusion (64D) | CPU-only")