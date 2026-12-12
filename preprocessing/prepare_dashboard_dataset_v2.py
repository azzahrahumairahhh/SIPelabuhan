"""Membuat dataset aktif dashboard dari hasil scraping dan prediksi model v2.

File hasil tidak memuat nama maupun metadata reviewer. Dashboard memakai file ini,
sedangkan final_dataset.csv lama tetap dipertahankan sebagai arsip pembanding.
"""

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aspect.aspect import AspectExtractor

INPUT = ROOT / "data/processed/final_dataset_v2_predicted.csv"
OUTPUT = ROOT / "data/processed/final_dataset_dashboard_v2.csv"


def main() -> None:
    df = pd.read_csv(INPUT)
    required = {"location", "rating", "time", "text", "semi_clean_text", "final_text", "wordcloud_text", "sentiment_svm"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Kolom input belum lengkap: {', '.join(sorted(missing))}")

    # Kamus aspek membutuhkan istilah yang belum distemming agar kata seperti
    # 'ruang tunggu' dan 'boarding pass' tetap dapat terdeteksi.
    extractor = AspectExtractor(method="rule-based")
    df = extractor.process_dataframe(df, text_column="semi_clean_text")
    df["sentiment"] = df["sentiment_svm"].astype(str).str.upper()
    df["dataset_version"] = "scraping_v2_svm_v2"

    keep = [
        "location", "rating", "time", "text", "semi_clean_text", "final_text",
        "wordcloud_text", "sentiment", "aspects", "sentiment_actual", "sentiment_svm",
        "prob_negatif", "prob_netral", "prob_positif", "dataset_version",
    ]
    dashboard = df[[column for column in keep if column in df.columns]].copy()
    dashboard.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(f"Dataset dashboard dibuat: {OUTPUT}")
    print(f"Jumlah ulasan: {len(dashboard)}")
    print("Distribusi prediksi:")
    print(dashboard["sentiment"].value_counts().to_string())


if __name__ == "__main__":
    main()
