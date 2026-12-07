from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.features_model import PathoShiftModel
from src.perturbations import apply_deterministic_perturbation
from src.utils import CLASSES, resolve_image_path


def generate_figures(
    val_manifest: str | Path,
    rob_manifest: str | Path,
    data_root: str | Path,
    models_dir: str | Path,
    outputs_dir: str | Path,
) -> None:
    data_root = Path(data_root)
    models_dir = Path(models_dir)
    outputs_dir = Path(outputs_dir)
    fig_dir = outputs_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(outputs_dir / "metrics_summary.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    rob_df = pd.read_csv(rob_manifest)
    base_rob = pd.read_csv(outputs_dir / "all_predictions" / "baseline_robustness.csv")
    prop_rob = pd.read_csv(outputs_dir / "all_predictions" / "proposed_full_robustness.csv")

    prop_model = PathoShiftModel.load(models_dir / "proposed_full.joblib")

    # 1. Perturbação vs. Pré-processamento Proposto (1 exemplo por perturbação)
    ptypes = ["brightness_contrast", "jpeg", "gaussian_blur", "gaussian_noise"]
    fig, axes = plt.subplots(4, 3, figsize=(9.5, 11.5))
    col_titles = ["Original (Validação)", "Perturbada (Robustness)", "Após Pré-processamento"]
    for row_idx, pt in enumerate(ptypes):
        sample = rob_df[rob_df["perturbation"] == pt].iloc[0]
        orig_path = resolve_image_path(data_root, sample["source_image_path"])
        orig_bgr = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
        pert_bgr = apply_deterministic_perturbation(
            orig_bgr, sample["perturbation"], sample["parameters"], int(sample["seed"])
        )
        proc_bgr = prop_model.preprocessor.transform_bgr(pert_bgr)

        imgs_rgb = [
            cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(pert_bgr, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB),
        ]
        for col_idx, img_rgb in enumerate(imgs_rgb):
            ax = axes[row_idx, col_idx]
            ax.imshow(img_rgb)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(f"{pt}\n({sample['parameters']})", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    plt.tight_layout()
    plt.savefig(fig_dir / "fig_perturbations_and_preproc.png", dpi=200)
    plt.close()

    # 2. Matrizes de Confusão da Proposta (Validação vs Robustez)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for idx, split_key in enumerate(["validation", "robustness"]):
        cm = np.array(metrics["models"]["proposed_full"][split_key]["confusion_matrix"], dtype=float)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            ax=axes[idx],
            cbar=False,
        )
        f1_val = metrics["models"]["proposed_full"][split_key]["f1_macro"]
        title_str = "Validação Limpa" if split_key == "validation" else "Conjunto de Robustez"
        axes[idx].set_title(f"{title_str} (F1-macro = {f1_val:.4f})")
        axes[idx].set_xlabel("Classe Predita")
        axes[idx].set_ylabel("Classe Real")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig_confusion_matrices.png", dpi=200)
    plt.close()

    # 3. Comparação de Ablação e Desempenho por Perturbação
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    order = [
        "baseline",
        "ablation_preproc_classic",
        "ablation_resnet_raw",
        "ablation_resnet_color",
        "proposed_full",
    ]
    labels_short = [
        "Baseline\n(Clássico)",
        "Ablação 1\n(Clássico+Proc)",
        "Ablação 2\n(ResNet Raw)",
        "Ablação 3\n(ResNet+Cor)",
        "Proposta\n(Completa)",
    ]

    val_scores = [metrics["models"][m]["validation"]["f1_macro"] for m in order]
    rob_scores = [metrics["models"][m]["robustness"]["f1_macro"] for m in order]

    x = np.arange(len(order))
    width = 0.36
    axes[0].bar(x - width / 2, val_scores, width, label="Validação Limpa", color="#2b5c8f")
    axes[0].bar(x + width / 2, rob_scores, width, label="Robustez", color="#d95f02")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels_short, fontsize=8)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("F1-macro")
    axes[0].set_title("Ablação: Validação vs. Robustez")
    axes[0].legend()

    base_pert = [metrics["models"]["baseline"]["robustness"]["by_perturbation"][p]["f1_macro"] for p in ptypes]
    prop_pert = [metrics["models"]["proposed_full"]["robustness"]["by_perturbation"][p]["f1_macro"] for p in ptypes]
    xp = np.arange(len(ptypes))
    axes[1].bar(xp - width / 2, base_pert, width, label="Baseline", color="#7570b3")
    axes[1].bar(xp + width / 2, prop_pert, width, label="Proposta Completa", color="#1b9e77")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(
        ["Brilho/\nContraste", "Compressão\nJPEG", "Desfoque\nGaussiano", "Ruído\nGaussiano"],
        fontsize=8.5,
    )
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("F1-macro")
    axes[1].set_title("F1-macro por Tipo de Perturbação")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(fig_dir / "fig_model_comparison.png", dpi=200)
    plt.close()

    # 4. Análise visual de erros: casos resgatados vs. falhas difíceis
    merged = rob_df.copy()
    merged["base_pred"] = base_rob["predicted_label"]
    merged["prop_pred"] = prop_rob["predicted_label"]
    merged["prop_conf"] = prop_rob["confidence"]

    rescued = merged[(merged["base_pred"] != merged["label"]) & (merged["prop_pred"] == merged["label"])]
    both_wrong = merged[(merged["base_pred"] != merged["label"]) & (merged["prop_pred"] != merged["label"])]

    selected_rows = []
    for df_sub, tag in [(rescued, "Resgatado pela Proposta"), (both_wrong, "Falha em Ambos")]:
        for _, r in df_sub.head(3).iterrows():
            selected_rows.append((r, tag))

    if selected_rows:
        n_cols = len(selected_rows)
        fig, axes = plt.subplots(2, n_cols, figsize=(3.2 * n_cols, 6.2))
        if n_cols == 1:
            axes = np.expand_dims(axes, axis=1)
        for col, (r, tag) in enumerate(selected_rows):
            orig_path = resolve_image_path(data_root, r["source_image_path"])
            orig = cv2.imread(str(orig_path), cv2.IMREAD_COLOR)
            pert = apply_deterministic_perturbation(orig, r["perturbation"], r["parameters"], int(r["seed"]))
            proc = prop_model.preprocessor.transform_bgr(pert)

            axes[0, col].imshow(cv2.cvtColor(pert, cv2.COLOR_BGR2RGB))
            axes[0, col].set_title(
                f"{tag}\nReal: {r['label']} | Pert: {r['perturbation']}",
                fontsize=8,
                fontweight="bold",
            )
            axes[0, col].axis("off")

            axes[1, col].imshow(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
            axes[1, col].set_title(
                f"Base: {r['base_pred']} | Prop: {r['prop_pred']} ({r['prop_conf']:.2f})",
                fontsize=8,
            )
            axes[1, col].axis("off")

        plt.tight_layout()
        plt.savefig(fig_dir / "fig_error_analysis_cases.png", dpi=200)
        plt.close()

    print(f"Figuras salvas em {fig_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-manifest", default="manifests/validation.csv")
    parser.add_argument("--rob-manifest", default="manifests/robustness.csv")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--outputs-dir", default="outputs")
    args = parser.parse_args()
    generate_figures(args.val_manifest, args.rob_manifest, args.data_root, args.models_dir, args.outputs_dir)
    