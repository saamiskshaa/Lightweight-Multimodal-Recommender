from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def save(df: pd.DataFrame, name: str):
    out = RESULTS_DIR / name
    df.to_csv(out, index=False)
    print("Saved:", out)

def main():
    # 1) Amazon full dataset (text-only)
    amazon_full = pd.DataFrame([
        {"dataset":"Amazon-Electronics","setting":"full_11958","scenario":"normal","model":"text_only_tfidf50k","k":10,
         "users_evaluated":109007,"recall":0.1037,"precision":0.0104,"ndcg":0.0843},

        {"dataset":"Amazon-Electronics","setting":"full_11958","scenario":"cold_start_500_items","model":"text_only_tfidf50k","k":10,
         "users_evaluated":6394,"recall":0.0288,"precision":0.0029,"ndcg":0.0168},

        {"dataset":"Amazon-Electronics","setting":"full_11958","scenario":"missing_text_30pct","model":"text_only_tfidf50k","k":10,
         "users_evaluated":109007,"recall":0.0695,"precision":0.0069,"ndcg":0.0585},
    ])
    save(amazon_full, "amazon_full_text_only.csv")

    # 2) Amazon subset (image-available, 1997 items): normal + robustness + cold-start
    amazon_subset = pd.DataFrame([
        {"dataset":"Amazon-Electronics","setting":"subset_1997","scenario":"normal","model":"image_only_mobilenetv2","k":10,
         "users_evaluated":12976,"recall":0.1087,"precision":0.0109,"ndcg":0.0853},

        {"dataset":"Amazon-Electronics","setting":"subset_1997","scenario":"normal","model":"text_only_svd256","k":10,
         "users_evaluated":12976,"recall":0.3389,"precision":0.0339,"ndcg":0.3178},

        {"dataset":"Amazon-Electronics","setting":"subset_1997","scenario":"normal","model":"early_fusion_concat512","k":10,
         "users_evaluated":12976,"recall":0.3868,"precision":0.0387,"ndcg":0.3198},

        {"dataset":"Amazon-Electronics","setting":"subset_1997","scenario":"missing_text_30pct","model":"early_fusion_concat512","k":10,
         "users_evaluated":12976,"recall":0.3526,"precision":0.0353,"ndcg":0.3017},

        {"dataset":"Amazon-Electronics","setting":"subset_1997","scenario":"cold_start_200_items","model":"text_only_svd256","k":10,
         "users_evaluated":1111,"recall":0.1062,"precision":0.0106,"ndcg":0.0737},

        {"dataset":"Amazon-Electronics","setting":"subset_1997","scenario":"cold_start_200_items","model":"early_fusion_concat512","k":10,
         "users_evaluated":1111,"recall":0.1224,"precision":0.0122,"ndcg":0.0877},
    ])
    save(amazon_subset, "amazon_subset_main_comparisons.csv")

    # 3) Weighted late fusion study (ALIGNED)
    amazon_weighted = pd.DataFrame([
        {"dataset":"Amazon-Electronics","setting":"subset_1997","scenario":"normal","model":"weighted_late_fusion","alpha_text":0.3,"k":10,
         "users_evaluated":12976,"recall":0.3947,"precision":0.0395,"ndcg":0.2553},

        {"dataset":"Amazon-Electronics","setting":"subset_1997","scenario":"normal","model":"weighted_late_fusion","alpha_text":0.5,"k":10,
         "users_evaluated":12976,"recall":0.3863,"precision":0.0386,"ndcg":0.2564},

        {"dataset":"Amazon-Electronics","setting":"subset_1997","scenario":"normal","model":"weighted_late_fusion","alpha_text":0.7,"k":10,
         "users_evaluated":12976,"recall":0.3837,"precision":0.0384,"ndcg":0.3164},
    ])
    save(amazon_weighted, "amazon_subset_weighted_fusion.csv")

    # 4) One combined file (easy for plotting)
    combined = pd.concat([amazon_full, amazon_subset, amazon_weighted], ignore_index=True)
    save(combined, "amazon_all_results_combined.csv")

    print("\nDone. Files created in:", RESULTS_DIR)

if __name__ == "__main__":
    main()