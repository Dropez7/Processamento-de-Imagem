from __future__ import annotations

import random
from pathlib import Path
from typing import List

import numpy as np
import torch

CLASSES: List[str] = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
SEED: int = 42

# Configuração entregue em predictions_*.csv: a de maior F1-macro em validation.csv
# (ver outputs/metrics_summary.json). robustness.csv não participa da escolha.
FINAL_MODEL: str = "ablation_resnet_raw"


def set_global_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_image_path(data_root: str | Path, rel_path: str) -> Path:
    """
    Resolve o caminho da imagem .tif lidando automaticamente com a extração
    simples (NCT-CRC-HE-100K-NONORM/ADI/...) ou dupla
    (NCT-CRC-HE-100K-NONORM/NCT-CRC-HE-100K-NONORM/ADI/...).
    """
    root = Path(data_root)
    candidates = [
        root / rel_path,
        root / "NCT-CRC-HE-100K-NONORM" / rel_path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Imagem '{rel_path}' não encontrada. Caminhos testados: {[str(c) for c in candidates]}"
    )