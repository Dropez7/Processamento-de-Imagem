from __future__ import annotations

from pathlib import Path
from typing import List, Literal

import cv2
import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms

from src.preprocessing import HistopathPreprocessor

BackboneType = Literal["classic", "resnet18"]


def _compute_lbp_hist(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.int16)
    center = g[1:-1, 1:-1]
    code = np.zeros_like(center, dtype=np.uint8)
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = g[1 + dy : g.shape[0] - 1 + dy, 1 + dx : g.shape[1] - 1 + dx]
        code |= ((neighbor >= center).astype(np.uint8) << bit)
    hist, _ = np.histogram(code.ravel(), bins=32, range=(0, 256), density=True)
    return hist.astype(np.float32)


def extract_classic_features(img_rgb: np.ndarray) -> np.ndarray:
    """Descritores clássicos de cor (RGB/HSV) e textura (LBP, Sobel, Laplaciano)."""
    feats = []
    for c in range(3):
        chan = img_rgb[:, :, c]
        hist, _ = np.histogram(chan.ravel(), bins=16, range=(0, 256), density=True)
        feats.append(hist.astype(np.float32))
        feats.append(np.array([chan.mean(), chan.std()], dtype=np.float32))

    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    for c in range(3):
        chan = hsv[:, :, c]
        hist, _ = np.histogram(chan.ravel(), bins=16, range=(0, 256), density=True)
        feats.append(hist.astype(np.float32))

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    feats.append(_compute_lbp_hist(gray))

    sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(sobelx, sobely)
    lap = cv2.Laplacian(gray, cv2.CV_32F)

    texture_stats = np.array(
        [
            grad_mag.mean(),
            grad_mag.std(),
            float(np.percentile(grad_mag, 90)),
            lap.var(),
            np.abs(lap).mean(),
        ],
        dtype=np.float32,
    )
    feats.append(texture_stats)
    return np.concatenate(feats, axis=0)


class ResNet18FeatureExtractor:
    """Extrator visual leve (ResNet18, ~44.6 MiB) executável localmente em CPU."""

    def __init__(self, weights_path: str | Path | None = None, device: str = "cpu") -> None:
        self.device = torch.device(device)
        if weights_path is not None and Path(weights_path).exists():
            net = models.resnet18(weights=None)
            state = torch.load(str(weights_path), map_location="cpu", weights_only=True)
            net.load_state_dict(state)
        else:
            net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        self.raw_resnet = net
        self.encoder = nn.Sequential(*list(net.children())[:-1]).to(self.device)
        self.encoder.eval()

        self.tf = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def save_weights(self, weights_path: str | Path) -> None:
        torch.save(self.raw_resnet.state_dict(), str(weights_path))

    @torch.inference_mode()
    def extract_batch(self, imgs_rgb: List[np.ndarray]) -> np.ndarray:
        tensors = torch.stack([self.tf(img) for img in imgs_rgb], dim=0).to(self.device)
        emb = self.encoder(tensors).squeeze(-1).squeeze(-1)
        return emb.cpu().numpy().astype(np.float32)


class PathoShiftModel:
    """Encapsula pré-processador, extrator de features e classificador calibrado."""

    def __init__(
        self,
        name: str,
        preprocessor: HistopathPreprocessor,
        backbone: BackboneType = "resnet18",
        seed: int = 42,
        c_reg: float = 1.0,
    ) -> None:
        self.name = name
        self.preprocessor = preprocessor
        self.backbone = backbone
        self.seed = seed
        self.clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "logreg",
                    LogisticRegression(
                        C=c_reg,
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def extract_features_from_bgr_list(
        self,
        imgs_bgr: List[np.ndarray],
        resnet_extractor: ResNet18FeatureExtractor | None = None,
        batch_size: int = 64,
    ) -> np.ndarray:
        imgs_rgb = [self.preprocessor.transform_rgb(img) for img in imgs_bgr]
        if self.backbone == "classic":
            return np.vstack([extract_classic_features(img) for img in imgs_rgb])

        if resnet_extractor is None:
            raise ValueError("resnet_extractor é obrigatório quando backbone='resnet18'.")

        batches = []
        for i in range(0, len(imgs_rgb), batch_size):
            batches.append(resnet_extractor.extract_batch(imgs_rgb[i : i + batch_size]))
        return np.vstack(batches)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PathoShiftModel":
        self.clf.fit(X, y)
        return self

    def predict_with_confidence(self, X: np.ndarray) -> tuple[List[str], np.ndarray]:
        probs = self.clf.predict_proba(X)
        pred_idx = np.argmax(probs, axis=1)
        confidences = np.clip(probs[np.arange(len(pred_idx)), pred_idx], 0.0, 1.0)
        pred_labels = [str(self.clf.classes_[idx]) for idx in pred_idx]
        return pred_labels, confidences

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "PathoShiftModel":
        return joblib.load(path)