"""Latih dan evaluasi model SVM dari dataset hasil scraping versi 2.

Skrip ini sengaja tidak menyentuh model/dataset aktif. Semua hasil disimpan
ke data/models/v2 dan data/processed agar dapat divalidasi sebelum dashboard
beralih ke dataset terbaru.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight


LABELS = ["NEGATIF", "NETRAL", "POSITIF"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Latih SVM versi 2 tanpa menimpa model aktif.")
    parser.add_argument(
        "--input",
        default="data/processed/final_dataset_v2.csv",
        help="Dataset hasil preprocessing.",
    )
    parser.add_argument(
        "--output",
        default="data/processed/final_dataset_v2_predicted.csv",
        help="Dataset dengan kolom prediksi SVM.",
    )
    parser.add_argument(
        "--model-dir",
        default="data/models/v2",
        help="Folder artefak model versi 2.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    model_dir = Path(args.model_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {input_path}")

    df = pd.read_csv(input_path)
    required = {"final_text", "sentiment_actual"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Kolom wajib belum tersedia: {', '.join(sorted(missing))}")

    df = df.dropna(subset=["final_text", "sentiment_actual"]).copy()
    df["final_text"] = df["final_text"].astype(str).str.strip()
    df = df[df["final_text"].ne("")].copy()
    if df["sentiment_actual"].nunique() < 3:
        raise ValueError("Dataset harus memiliki tiga kelas sentimen untuk pelatihan stratified.")

    print(f"Dataset siap latih: {len(df)} ulasan")
    print("Distribusi label target (dari rating):")
    print(df["sentiment_actual"].value_counts().reindex(LABELS, fill_value=0).to_string())

    x_train, x_test, y_train, y_test = train_test_split(
        df["final_text"],
        df["sentiment_actual"],
        test_size=0.20,
        random_state=42,
        stratify=df["sentiment_actual"],
    )

    vectorizer_eval = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    x_train_vec = vectorizer_eval.fit_transform(x_train)
    x_test_vec = vectorizer_eval.transform(x_test)

    weights = compute_class_weight(
        class_weight="balanced", classes=np.array(sorted(y_train.unique())), y=y_train
    )
    class_weights = dict(zip(sorted(y_train.unique()), map(float, weights)))
    model_eval = SVC(
        kernel="linear", C=1.0, probability=True, class_weight=class_weights, random_state=42
    )
    model_eval.fit(x_train_vec, y_train)
    y_pred = model_eval.predict(x_test_vec)

    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    metrics = {
        "dataset": str(input_path),
        "total_rows": int(len(df)),
        "test_rows": int(len(y_test)),
        "label_source": "sentiment_actual diturunkan dari rating (1-2 negatif, 3 netral, 4-5 positif)",
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_weighted": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "labels": LABELS,
        "class_weights": class_weights,
        "classification_report": classification_report(y_test, y_pred, labels=LABELS, output_dict=True, zero_division=0),
    }

    # Final production model dilatih ulang pada seluruh data, setelah metrik holdout dicatat.
    vectorizer_final = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    x_all_vec = vectorizer_final.fit_transform(df["final_text"])
    full_weights = compute_class_weight(
        class_weight="balanced", classes=np.array(sorted(df["sentiment_actual"].unique())), y=df["sentiment_actual"]
    )
    model_final = SVC(
        kernel="linear", C=1.0, probability=True,
        class_weight=dict(zip(sorted(df["sentiment_actual"].unique()), map(float, full_weights))),
        random_state=42,
    )
    model_final.fit(x_all_vec, df["sentiment_actual"])

    probabilities = model_final.predict_proba(x_all_vec)
    df["sentiment_svm"] = model_final.predict(x_all_vec)
    for index, label in enumerate(model_final.classes_):
        df[f"prob_{label.lower()}"] = probabilities[:, index]

    model_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_final, model_dir / "svm_model_v2.pkl")
    joblib.dump(vectorizer_final, model_dir / "tfidf_vectorizer_v2.pkl")
    (model_dir / "eval_metrics_v2.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(output_path, index=False)

    print("\nEvaluasi holdout 80:20")
    print(f"Accuracy : {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision_weighted']:.2%}")
    print(f"Recall   : {metrics['recall_weighted']:.2%}")
    print(f"F1 macro : {metrics['f1_macro']:.2%}")
    print(f"Output   : {output_path}")
    print(f"Model    : {model_dir}")


if __name__ == "__main__":
    main()
