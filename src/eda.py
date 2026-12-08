"""
Módulo de EDA para PathoShift-CRC.

Inspeciona manifests/train.csv: distribuição das 9 classes, dimensões das imagens,
estatísticas de cor (RGB, HSV, LAB) e métricas de nitidez (variância do Laplaciano).
Salva figuras em outputs/figures/.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

from src.utils import CLASSES, SEED, resolve_image_path

LABELS: List[str] = CLASSES


def load_manifest(manifest_path: str | Path) -> pd.DataFrame:
    """Carrega um manifesto CSV."""
    return pd.read_csv(manifest_path)


def sharpness(image: np.ndarray) -> float:
    """Variância do Laplaciano como métrica de foco/nitidez."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def color_stats(image: np.ndarray) -> Dict[str, float]:
    """Estatísticas médias e desvios de RGB, HSV e LAB."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    return {
        "r_mean": float(image[:, :, 2].mean()),
        "g_mean": float(image[:, :, 1].mean()),
        "b_mean": float(image[:, :, 0].mean()),
        "r_std": float(image[:, :, 2].std()),
        "g_std": float(image[:, :, 1].std()),
        "b_std": float(image[:, :, 0].std()),
        "h_mean": float(hsv[:, :, 0].mean()),
        "s_mean": float(hsv[:, :, 1].mean()),
        "v_mean": float(hsv[:, :, 2].mean()),
        "l_mean": float(lab[:, :, 0].mean()),
        "a_mean": float(lab[:, :, 1].mean()),
        "b_lab_mean": float(lab[:, :, 2].mean()),
    }


def run_eda(
    train_manifest: str | Path,
    validation_manifest: str | Path,
    images_root: str | Path,
    output_dir: str | Path,
    sample_size: int = 500,
) -> Dict[str, object]:
    """Executa EDA no treino e validação."""
    output_dir = Path(output_dir)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    train_df = load_manifest(train_manifest)
    val_df = load_manifest(validation_manifest)

    # Distribuição de classes no treino e validação
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.countplot(data=train_df, x="label", hue="label", order=LABELS, ax=axes[0], palette="muted", legend=False)
    axes[0].set_title(f"Distribuição de classes — train (n={len(train_df)})")
    axes[0].set_xlabel("Classe")
    axes[0].set_ylabel("Contagem")
    axes[0].tick_params(axis="x", rotation=45)

    sns.countplot(data=val_df, x="label", hue="label", order=LABELS, ax=axes[1], palette="muted", legend=False)
    axes[1].set_title(f"Distribuição de classes — validation (n={len(val_df)})")
    axes[1].set_xlabel("Classe")
    axes[1].set_ylabel("Contagem")
    axes[1].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(output_dir / "figures" / "class_distribution.png", dpi=150)
    plt.close()

    print(f"Train classes: {dict(Counter(train_df['label']))}")
    print(f"Validation classes: {dict(Counter(val_df['label']))}")

    # Amostra estratificada para estatísticas de cor e nitidez
    per_class = max(1, sample_size // len(LABELS))
    train_sample = (
        train_df.groupby("label", group_keys=False)
        .sample(n=per_class, random_state=SEED)
        .reset_index(drop=True)
    )

    rows: List[Dict[str, object]] = []
    for _, row in tqdm(
        train_sample.iterrows(),
        total=len(train_sample),
        desc="Estatísticas de cor/nitidez (amostra)",
    ):
        img_path = resolve_image_path(images_root, row["image_path"])
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        row_stats: Dict[str, object] = {
            "image_id": row["image_id"],
            "label": row["label"],
            "height": int(image.shape[0]),
            "width": int(image.shape[1]),
            "sharpness": sharpness(image),
        }
        row_stats.update(color_stats(image))
        rows.append(row_stats)

    stats_df = pd.DataFrame(rows)
    stats_csv = output_dir / "color_sharpness_stats.csv"
    stats_df.to_csv(stats_csv, index=False)

    # Histogramas de cor por classe (média por canal)
    fig, axes = plt.subplots(3, 3, figsize=(14, 12))
    for idx, label in enumerate(LABELS):
        ax = axes[idx // 3, idx % 3]
        sub = stats_df[stats_df["label"] == label]
        if len(sub) == 0:
            continue
        ax.hist(sub["r_mean"], bins=15, alpha=0.5, label="R mean", color="red")
        ax.hist(sub["g_mean"], bins=15, alpha=0.5, label="G mean", color="green")
        ax.hist(sub["b_mean"], bins=15, alpha=0.5, label="B mean", color="blue")
        ax.set_title(label)
        ax.set_xlabel("Valor médio de canal")
        ax.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(output_dir / "figures" / "color_histograms.png", dpi=150)
    plt.close()

    # Boxplot de nitidez por classe
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=stats_df, x="label", y="sharpness", hue="label", order=LABELS, palette="muted", legend=False)
    plt.title("Nitidez (variância do Laplaciano) por classe")
    plt.xlabel("Classe")
    plt.ylabel("Variância do Laplaciano")
    plt.tight_layout()
    plt.savefig(output_dir / "figures" / "sharpness_boxplot.png", dpi=150)
    plt.close()

    # Grade 3x3 com 1 exemplo representativo por classe
    fig, axes = plt.subplots(3, 3, figsize=(9, 9))
    for idx, label in enumerate(LABELS):
        ax = axes[idx // 3, idx % 3]
        sample_row = train_df[train_df["label"] == label].iloc[0]
        img_path = resolve_image_path(images_root, sample_row["image_path"])
        img_rgb = cv2.cvtColor(cv2.imread(str(img_path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(f"{label} ({sample_row['image_id']})", fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    # Grade de fotos: JPEG (qualidade 90) ocupa uma fração do PNG
    plt.savefig(output_dir / "figures" / "class_examples_grid.jpg", dpi=150, pil_kwargs={"quality": 90})
    plt.close()

    summary = {
        "train_count": int(len(train_df)),
        "validation_count": int(len(val_df)),
        "train_classes": {k: int(v) for k, v in Counter(train_df["label"]).items()},
        "validation_classes": {k: int(v) for k, v in Counter(val_df["label"]).items()},
        "dimensions": sorted({f"{r['height']}x{r['width']}" for r in rows}),
        "sharpness_stats": stats_df.groupby("label")["sharpness"].describe().round(2).to_dict(),
        "color_stats": stats_df[
            ["r_mean", "g_mean", "b_mean", "h_mean", "s_mean", "v_mean", "l_mean", "a_mean", "b_lab_mean"]
        ]
        .describe()
        .round(2)
        .to_dict(),
    }
    with open(output_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"EDA concluído. Figuras em: {output_dir / 'figures'}")
    print(f"Estatísticas salvas em: {stats_csv}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA do PathoShift-CRC")
    parser.add_argument("--train-manifest", default="manifests/train.csv")
    parser.add_argument("--validation-manifest", default="manifests/validation.csv")
    parser.add_argument("--images-root", default=".")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--sample-size", type=int, default=500)
    args = parser.parse_args()
    run_eda(
        args.train_manifest,
        args.validation_manifest,
        args.images_root,
        args.output_dir,
        args.sample_size,
    )


if __name__ == "__main__":
    main()