from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm

from src.features_model import PathoShiftModel, ResNet18FeatureExtractor
from src.perturbations import apply_deterministic_perturbation
from src.utils import CLASSES, FINAL_MODEL, resolve_image_path


def build_robustness_images(rob_df: pd.DataFrame, data_root: Path) -> List[np.ndarray]:
    imgs = []
    for _, row in tqdm(rob_df.iterrows(), total=len(rob_df), desc="Aplicando perturbações robustness.csv"):
        img_path = resolve_image_path(data_root, row["source_image_path"])
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Falha ao ler imagem: {img_path}")
        perturbed = apply_deterministic_perturbation(
            img_bgr=img,
            perturbation=row["perturbation"],
            parameters=row["parameters"],
            seed=int(row["seed"]),
        )
        imgs.append(perturbed)
    return imgs


def compute_detailed_metrics(
    y_true: List[str],
    y_pred: List[str],
    perturbations: List[str] | None = None,
) -> Dict[str, object]:
    acc = float(accuracy_score(y_true, y_pred))
    f1_mac = float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0))
    rep = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES).tolist()

    by_class = {
        cls: {
            "precision": round(float(rep[cls]["precision"]), 6),
            "recall": round(float(rep[cls]["recall"]), 6),
            "f1": round(float(rep[cls]["f1-score"]), 6),
            "support": int(rep[cls]["support"]),
        }
        for cls in CLASSES
    }

    by_perturbation = {}
    if perturbations is not None:
        df_tmp = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "pert": perturbations})
        for ptype, grp in df_tmp.groupby("pert"):
            p_acc = float(accuracy_score(grp["y_true"], grp["y_pred"]))
            p_f1 = float(
                f1_score(grp["y_true"], grp["y_pred"], labels=CLASSES, average="macro", zero_division=0)
            )
            by_perturbation[str(ptype)] = {
                "samples": int(len(grp)),
                "accuracy": round(p_acc, 6),
                "f1_macro": round(p_f1, 6),
            }

    return {
        "samples": int(len(y_true)),
        "accuracy": round(acc, 6),
        "f1_macro": round(f1_mac, 6),
        "by_class": by_class,
        "by_perturbation": by_perturbation,
        "confusion_matrix_labels": CLASSES,
        "confusion_matrix": cm,
    }


def run_node_evaluator(manifest_path: Path, pred_path: Path, out_json: Path) -> None:
    if shutil.which("node") is None:
        print(
            f"[AVISO] Node.js não encontrado no PATH. Rode manualmente:\n"
            f"  node evaluate_pathoshift_crc.mjs --manifest {manifest_path} --predictions {pred_path} --output {out_json}"
        )
        return
    cmd = [
        "node",
        "evaluate_pathoshift_crc.mjs",
        "--manifest",
        str(manifest_path),
        "--predictions",
        str(pred_path),
        "--output",
        str(out_json),
    ]
    subprocess.run(cmd, check=True)


def evaluate_all(
    val_manifest: str | Path,
    rob_manifest: str | Path,
    data_root: str | Path,
    models_dir: str | Path,
    outputs_dir: str | Path,
) -> None:
    data_root = Path(data_root)
    models_dir = Path(models_dir)
    outputs_dir = Path(outputs_dir)
    preds_dir = outputs_dir / "all_predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    val_df = pd.read_csv(val_manifest)
    rob_df = pd.read_csv(rob_manifest)

    imgs_val = []
    for p in tqdm(val_df["image_path"], desc="Lendo imagens de validação"):
        img_path = resolve_image_path(data_root, p)
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Falha ao ler imagem: {img_path}")
        imgs_val.append(img)
    imgs_rob = build_robustness_images(rob_df, data_root)

    # Força inferência estritamente em CPU conforme Seção 11.4 (< 10 min por manifesto)
    resnet_cpu = ResNet18FeatureExtractor(
        weights_path=models_dir / "resnet18_weights.pt",
        device="cpu",
    )

    model_names = [
        "baseline",
        "ablation_preproc_classic",
        "ablation_resnet_raw",
        "ablation_resnet_color",
        "proposed_full",
    ]
    summary: Dict[str, object] = {"final_model": FINAL_MODEL, "models": {}}

    for name in model_names:
        print(f"\n=== Avaliando em CPU: {name} ===")
        model = PathoShiftModel.load(models_dir / f"{name}.joblib")
        ext = resnet_cpu if model.backbone == "resnet18" else None

        # 1. Validação limpa
        t0 = time.perf_counter()
        X_val = model.extract_features_from_bgr_list(imgs_val, resnet_extractor=ext, batch_size=64)
        val_preds, val_conf = model.predict_with_confidence(X_val)
        val_infer_sec = time.perf_counter() - t0

        val_out_df = pd.DataFrame(
            {
                "image_id": val_df["image_id"],
                "predicted_label": val_preds,
                "confidence": np.round(val_conf, 6),
            }
        )
        val_csv_path = preds_dir / f"{name}_validation.csv"
        val_out_df.to_csv(val_csv_path, index=False, encoding="utf-8")

        # 2. Robustez (perturbações determinísticas)
        t1 = time.perf_counter()
        X_rob = model.extract_features_from_bgr_list(imgs_rob, resnet_extractor=ext, batch_size=64)
        rob_preds, rob_conf = model.predict_with_confidence(X_rob)
        rob_infer_sec = time.perf_counter() - t1

        rob_out_df = pd.DataFrame(
            {
                "image_id": rob_df["image_id"],
                "predicted_label": rob_preds,
                "confidence": np.round(rob_conf, 6),
            }
        )
        rob_csv_path = preds_dir / f"{name}_robustness.csv"
        rob_out_df.to_csv(rob_csv_path, index=False, encoding="utf-8")

        val_metrics = compute_detailed_metrics(val_df["label"].tolist(), val_preds)
        rob_metrics = compute_detailed_metrics(
            rob_df["label"].tolist(),
            rob_preds,
            perturbations=rob_df["perturbation"].tolist(),
        )
        f1_drop = round(val_metrics["f1_macro"] - rob_metrics["f1_macro"], 6)
        rel_drop_pct = round((f1_drop / max(val_metrics["f1_macro"], 1e-8)) * 100.0, 2)

        summary["models"][name] = {
            "cpu_inference_validation_seconds": round(val_infer_sec, 3),
            "cpu_inference_robustness_seconds": round(rob_infer_sec, 3),
            "f1_macro_drop": f1_drop,
            "f1_macro_relative_drop_pct": rel_drop_pct,
            "validation": val_metrics,
            "robustness": rob_metrics,
        }

        print(
            f"[{name}] Val F1-macro={val_metrics['f1_macro']:.4f} ({val_infer_sec:.2f}s CPU) | "
            f"Rob F1-macro={rob_metrics['f1_macro']:.4f} ({rob_infer_sec:.2f}s CPU) | "
            f"Queda ΔF1={f1_drop:.4f} (-{rel_drop_pct:.2f}%)"
        )

        if name == FINAL_MODEL:
            val_out_df.to_csv("predictions_validation.csv", index=False, encoding="utf-8")
            rob_out_df.to_csv("predictions_robustness.csv", index=False, encoding="utf-8")
            run_node_evaluator(
                Path(val_manifest),
                Path("predictions_validation.csv"),
                outputs_dir / "official_eval_validation.json",
            )
            run_node_evaluator(
                Path(rob_manifest),
                Path("predictions_robustness.csv"),
                outputs_dir / "official_eval_robustness.json",
            )

    with open(outputs_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nResumo completo salvo em: {outputs_dir / 'metrics_summary.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-manifest", default="manifests/validation.csv")
    parser.add_argument("--rob-manifest", default="manifests/robustness.csv")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--outputs-dir", default="outputs")
    args = parser.parse_args()
    evaluate_all(args.val_manifest, args.rob_manifest, args.data_root, args.models_dir, args.outputs_dir)