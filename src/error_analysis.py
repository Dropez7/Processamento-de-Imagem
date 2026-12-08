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
from src.utils import CLASSES, FINAL_MODEL, resolve_image_path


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
    final_rob = pd.read_csv(outputs_dir / "all_predictions" / f"{FINAL_MODEL}_robustness.csv")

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
    # Grade de fotos: JPEG (qualidade 90) ocupa uma fração do PNG
    plt.savefig(fig_dir / "fig_perturbations_and_preproc.jpg", dpi=200, pil_kwargs={"quality": 90})
    plt.close()

    # 2. Matrizes de Confusão do modelo entregue (Validação vs Robustez)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for idx, split_key in enumerate(["validation", "robustness"]):
        cm = np.array(metrics["models"][FINAL_MODEL][split_key]["confusion_matrix"], dtype=float)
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
        f1_val = metrics["models"][FINAL_MODEL][split_key]["f1_macro"]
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
        "Ablação 2\n(ResNet Raw)\n[entregue]",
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
    axes[0].set_ylim(0, 1.15)
    axes[0].set_ylabel("F1-macro")
    axes[0].set_title("Ablação: Validação vs. Robustez")
    axes[0].legend(loc="upper center", ncol=2, fontsize=8)

    pert_models = [
        ("baseline", "Baseline (Clássico)", "#7570b3"),
        ("ablation_resnet_raw", "ResNet Raw (entregue)", "#2b5c8f"),
        ("proposed_full", "ResNet + Proc. Completo", "#1b9e77"),
    ]
    xp = np.arange(len(ptypes))
    bar_w = 0.26
    for k, (m_name, m_label, m_color) in enumerate(pert_models):
        scores = [metrics["models"][m_name]["robustness"]["by_perturbation"][p]["f1_macro"] for p in ptypes]
        axes[1].bar(xp + (k - 1) * bar_w, scores, bar_w, label=m_label, color=m_color)
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(
        ["Brilho/\nContraste", "Compressão\nJPEG", "Desfoque\nGaussiano", "Ruído\nGaussiano"],
        fontsize=8.5,
    )
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("F1-macro")
    axes[1].set_title("F1-macro por Tipo de Perturbação")
    axes[1].legend(loc="upper center", ncol=3, fontsize=7.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig_model_comparison.png", dpi=200)
    plt.close()

    # 4. Análise visual: acertos e falhas do modelo entregue no conjunto de robustez.
    # Linha 1: acerto de maior confiança por perturbação.
    # Linha 2: erro de maior confiança por perturbação (falhas mais "convictas").
    merged = rob_df.copy()
    merged["base_pred"] = base_rob["predicted_label"]
    merged["final_pred"] = final_rob["predicted_label"]
    merged["final_conf"] = final_rob["confidence"]
    correct = merged["final_pred"] == merged["label"]

    fig, axes = plt.subplots(2, len(ptypes), figsize=(3.0 * len(ptypes), 7.6))
    used_labels = {"Acerto": set(), "Falha": set()}
    for row_idx, (mask, tag) in enumerate([(correct, "Acerto"), (~correct, "Falha")]):
        for col, pt in enumerate(ptypes):
            ax = axes[row_idx, col]
            ax.axis("off")
            sub = merged[mask & (merged["perturbation"] == pt)]
            if len(sub) == 0:
                continue
            if tag == "Acerto":
                # Prioriza casos em que o baseline errou, para ilustrar o ganho do modelo entregue
                rescued = sub[sub["base_pred"] != sub["label"]]
                sub = rescued if len(rescued) else sub
            # Evita repetir a mesma classe real na linha, para mostrar casos variados
            fresh = sub[~sub["label"].isin(used_labels[tag])]
            sub = fresh if len(fresh) else sub
            r = sub.sort_values(["final_conf", "image_id"], ascending=[False, True]).iloc[0]
            used_labels[tag].add(r["label"])
            orig = cv2.imread(str(resolve_image_path(data_root, r["source_image_path"])), cv2.IMREAD_COLOR)
            pert = apply_deterministic_perturbation(orig, r["perturbation"], r["parameters"], int(r["seed"]))
            ax.imshow(cv2.cvtColor(pert, cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"{tag} — {pt}\nReal: {r['label']} | Pred: {r['final_pred']} ({r['final_conf']:.2f})"
                f"\nBaseline: {r['base_pred']}",
                fontsize=8,
                fontweight="bold" if tag == "Falha" else "normal",
                color="#b2182b" if tag == "Falha" else "black",
            )

    plt.tight_layout(h_pad=3.0)
    plt.savefig(fig_dir / "fig_error_analysis_cases.jpg", dpi=200, pil_kwargs={"quality": 90})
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
    