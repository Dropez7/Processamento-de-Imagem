from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.features_model import PathoShiftModel, ResNet18FeatureExtractor
from src.preprocessing import HistopathPreprocessor
from src.utils import SEED, resolve_image_path, set_global_seed


def load_bgr_images(df: pd.DataFrame, data_root: Path, path_col: str = "image_path") -> List[np.ndarray]:
    imgs = []
    for rel_path in tqdm(df[path_col], desc=f"Lendo {len(df)} imagens"):
        full_path = resolve_image_path(data_root, rel_path)
        img = cv2.imread(str(full_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Falha ao ler imagem: {full_path}")
        imgs.append(img)
    return imgs


def train_all(
    train_manifest: str | Path,
    data_root: str | Path,
    models_dir: str | Path,
    outputs_dir: str | Path,
) -> None:
    set_global_seed(SEED)
    data_root = Path(data_root)
    models_dir = Path(models_dir)
    outputs_dir = Path(outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_manifest)
    assert len(train_df) == 9000, f"Esperadas 9000 imagens de treino, encontradas {len(train_df)}"

    train_paths = [resolve_image_path(data_root, p) for p in train_df["image_path"]]
    y_train = train_df["label"].to_numpy()
    imgs_train = load_bgr_images(train_df, data_root, "image_path")

    # Ajusta pré-processadores exclusivamente nas 9.000 imagens de treino
    t0 = time.perf_counter()
    preproc_none = HistopathPreprocessor(mode="none").fit(train_paths)
    preproc_color = HistopathPreprocessor(mode="color_only").fit(train_paths)
    preproc_full = HistopathPreprocessor(mode="full").fit(train_paths)
    fit_preproc_sec = time.perf_counter() - t0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    resnet = ResNet18FeatureExtractor(device=device)
    resnet.save_weights(models_dir / "resnet18_weights.pt")

    configs = [
        ("baseline", preproc_none, "classic", 1.0),
        ("ablation_preproc_classic", preproc_full, "classic", 1.0),
        ("ablation_resnet_raw", preproc_none, "resnet18", 1.0),
        ("ablation_resnet_color", preproc_color, "resnet18", 1.0),
        ("proposed_full", preproc_full, "resnet18", 1.0),
    ]

    training_log = {
        "seed": SEED,
        "train_samples": int(len(train_df)),
        "hardware_train": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "gpu_used": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU)",
        },
        "preproc_fit_seconds": round(fit_preproc_sec, 3),
        "reinhard_target_lab_mean": [round(float(x), 3) for x in preproc_full.target_lab_mean],
        "reinhard_target_lab_std": [round(float(x), 3) for x in preproc_full.target_lab_std],
        "models": {},
    }

    for model_name, preproc, backbone, c_reg in configs:
        print(f"\n--- Treinando: {model_name} (backbone={backbone}, preproc={preproc.mode}) ---")
        t_start = time.perf_counter()
        model = PathoShiftModel(
            name=model_name,
            preprocessor=preproc,
            backbone=backbone,
            seed=SEED,
            c_reg=c_reg,
        )
        X_train = model.extract_features_from_bgr_list(
            imgs_train,
            resnet_extractor=resnet if backbone == "resnet18" else None,
            batch_size=64,
        )
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - t_start

        out_path = models_dir / f"{model_name}.joblib"
        model.save(out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"Salvo em {out_path} ({size_mb:.2f} MiB) em {elapsed:.2f}s")

        training_log["models"][model_name] = {
            "backbone": backbone,
            "preproc_mode": preproc.mode,
            "feature_dim": int(X_train.shape[1]),
            "train_seconds": round(elapsed, 3),
            "artifact_size_mb": round(size_mb, 3),
        }

    with open(outputs_dir / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", default="manifests/train.csv")
    parser.add_argument("--data-root", default=".")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--outputs-dir", default="outputs")
    args = parser.parse_args()
    train_all(args.train_manifest, args.data_root, args.models_dir, args.outputs_dir)