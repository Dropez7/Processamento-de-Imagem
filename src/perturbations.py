from __future__ import annotations

from typing import Dict

import cv2
import numpy as np


def parse_parameters(param_str: str) -> Dict[str, float]:
    """Converte strings como 'brightness=0.15;contrast=1.20' em dicionário."""
    params: Dict[str, float] = {}
    if not param_str or not isinstance(param_str, str):
        return params
    for item in param_str.split(";"):
        item = item.strip()
        if "=" in item:
            k, v = item.split("=", 1)
            params[k.strip()] = float(v.strip())
    return params


def apply_deterministic_perturbation(
    img_bgr: np.ndarray,
    perturbation: str,
    parameters: str,
    seed: int,
) -> np.ndarray:
    """
    Aplica uma perturbação determinística conforme manifesto manifests/robustness.csv.
    Entrada e saída em BGR uint8 (224x224x3).
    """
    params = parse_parameters(parameters)
    ptype = perturbation.strip().lower()

    if ptype == "brightness_contrast":
        brightness = params.get("brightness", 0.0)
        contrast = params.get("contrast", 1.0)
        img_f = img_bgr.astype(np.float32) / 255.0
        out_f = img_f * contrast + brightness
        return np.clip(out_f * 255.0, 0.0, 255.0).astype(np.uint8)

    if ptype == "jpeg":
        quality = int(round(params.get("quality", 50)))
        ok, encoded = cv2.imencode(
            ".jpg",
            img_bgr,
            [int(cv2.IMWRITE_JPEG_QUALITY), quality],
        )
        if not ok:
            raise RuntimeError("Falha ao codificar JPEG na perturbação.")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("Falha ao decodificar JPEG na perturbação.")
        return decoded

    if ptype == "gaussian_blur":
        sigma = float(params.get("sigma", 1.0))
        return cv2.GaussianBlur(img_bgr, (0, 0), sigmaX=sigma, sigmaY=sigma)

    if ptype == "gaussian_noise":
        stddev = float(params.get("stddev", 10.0))
        rng = np.random.default_rng(int(seed))
        noise = rng.normal(loc=0.0, scale=stddev, size=img_bgr.shape).astype(np.float32)
        out_f = img_bgr.astype(np.float32) + noise
        return np.clip(out_f, 0.0, 255.0).astype(np.uint8)

    raise ValueError(f"Perturbação desconhecida: {perturbation}")