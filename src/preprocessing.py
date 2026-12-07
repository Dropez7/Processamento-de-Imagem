from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import cv2
import joblib
import numpy as np

PreprocMode = Literal["none", "color_only", "full"]


@dataclass
class HistopathPreprocessor:
    """
    Pipeline modular de processamento de imagens histopatológicas H&E:
    - 'none': imagem original sem transformação (baseline).
    - 'color_only': normalização de stain Reinhard em espaço CIE LAB (ablação).
    - 'full': filtragem bilateral preservadora de bordas + normalização Reinhard LAB
              + CLAHE suave no canal de luminância L.
    """

    mode: PreprocMode = "full"
    bilateral_d: int = 5
    bilateral_sigma_color: float = 35.0
    bilateral_sigma_space: float = 35.0
    clahe_clip_limit: float = 1.5
    clahe_grid_size: tuple[int, int] = (8, 8)
    target_lab_mean: np.ndarray | None = None
    target_lab_std: np.ndarray | None = None

    def fit(self, image_paths: Iterable[str | Path]) -> "HistopathPreprocessor":
        """Ajusta as estatísticas alvo CIE LAB exclusivamente no conjunto de treino."""
        if self.mode == "none":
            return self

        means = []
        stds = []
        for path in image_paths:
            img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise FileNotFoundError(f"Imagem não encontrada no fit: {path}")
            lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
            means.append(lab.mean(axis=(0, 1)))
            stds.append(lab.std(axis=(0, 1)))

        self.target_lab_mean = np.mean(means, axis=0).astype(np.float32)
        self.target_lab_std = np.mean(stds, axis=0).astype(np.float32)
        return self

    def _reinhard_lab(self, img_bgr: np.ndarray) -> np.ndarray:
        if self.target_lab_mean is None or self.target_lab_std is None:
            raise RuntimeError("HistopathPreprocessor precisa executar fit() antes de transform().")

        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        src_mean = lab.mean(axis=(0, 1))
        # Piso de std=2.0 evita amplificar ruído em fundo branco homogêneo (BACK)
        src_std = np.maximum(lab.std(axis=(0, 1)), 2.0)

        lab_norm = (lab - src_mean) * (self.target_lab_std / src_std) + self.target_lab_mean
        lab_norm = np.clip(lab_norm, 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(lab_norm, cv2.COLOR_LAB2BGR)

    def _apply_clahe_luminance(self, img_bgr: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=self.clahe_grid_size,
        )
        l_eq = clahe.apply(l_chan)
        merged = cv2.merge([l_eq, a_chan, b_chan])
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def transform_bgr(self, img_bgr: np.ndarray) -> np.ndarray:
        if self.mode == "none":
            return img_bgr

        out = img_bgr
        if self.mode == "full":
            out = cv2.bilateralFilter(
                out,
                d=self.bilateral_d,
                sigmaColor=self.bilateral_sigma_color,
                sigmaSpace=self.bilateral_sigma_space,
            )

        out = self._reinhard_lab(out)

        if self.mode == "full":
            out = self._apply_clahe_luminance(out)

        return out

    def transform_rgb(self, img_bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(self.transform_bgr(img_bgr), cv2.COLOR_BGR2RGB)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "HistopathPreprocessor":
        return joblib.load(path)