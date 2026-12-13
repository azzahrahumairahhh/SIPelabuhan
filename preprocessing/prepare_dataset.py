"""Membuat dataset hasil preprocessing tanpa menimpa dataset aktif dashboard.

Contoh uji kecil (tanpa penerjemahan):
    .\\.venv\\Scripts\\python.exe preprocessing\\prepare_dataset.py --limit 20

Proses final (aktifkan penerjemahan):
    .\\.venv\\Scripts\\python.exe preprocessing\\prepare_dataset.py --translate
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

# File ini dijalankan langsung dari folder preprocessing, sehingga import lokal
# dipakai agar tidak bergantung pada folder ini sebagai Python package.
from preprocessing import TextPreprocessor
DEFAULT_INPUT = ROOT / "data" / "raw" / "raw_reviews.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "final_dataset_v2.csv"


def rating_to_label(value):
    number = pd.to_numeric(pd.Series([value]).astype(str).str.extract(r"(\d+)")[0], errors="coerce").iloc[0]
    if pd.isna(number):
        return None
    if number >= 4:
        return "POSITIF"
    if number <= 2:
        return "NEGATIF"
    return "NETRAL"


def main():
    parser = argparse.ArgumentParser(description="Preprocess raw review Google Maps menjadi dataset versi baru.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Lokasi file raw review CSV")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Lokasi file hasil CSV")
    parser.add_argument("--limit", type=int, default=None, help="Batasi jumlah baris untuk uji coba")
    parser.add_argument("--translate", action="store_true", help="Terjemahkan ulasan non-Indonesia menggunakan Google Translate")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Raw dataset tidak ditemukan: {args.input}")

    raw = pd.read_csv(args.input)
    required = {"location", "rating", "time", "text"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(sorted(missing))}")

    if args.limit:
        raw = raw.head(args.limit).copy()

    initial_count = len(raw)
    processor = TextPreprocessor(translate_enabled=args.translate)
    processed = processor.process_dataframe(raw.copy(), text_col="text")

    # Data pribadi reviewer tidak ikut ke dataset final yang akan dipakai aplikasi.
    columns = ["location", "rating", "time", "text", "semi_clean_text", "final_text", "wordcloud_text"]
    final = processed[columns].copy()
    final["sentiment_actual"] = final["rating"].apply(rating_to_label)
    final = final.dropna(subset=["sentiment_actual", "final_text"])
    final = final[final["final_text"].str.strip().ne("")]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    final.to_csv(args.output, index=False, encoding="utf-8-sig")

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_file": str(args.input),
        "output_file": str(args.output),
        "translation_enabled": args.translate,
        "rows_raw": initial_count,
        "rows_final": len(final),
        "duplicates_removed_or_empty": initial_count - len(final),
        "locations": final["location"].value_counts().to_dict(),
        "rating_based_sentiment": final["sentiment_actual"].value_counts().to_dict(),
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 55)
    print("PREPROCESSING SELESAI")
    print(f"Raw: {initial_count} | Final: {len(final)}")
    print(f"Output: {args.output}")
    print(f"Ringkasan: {summary_path}")
    print("Catatan: kolom sentiment_actual adalah label awal dari rating, bukan prediksi SVM.")


if __name__ == "__main__":
    main()
