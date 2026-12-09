"""Configurações centralizadas, caminhos, seeds e hiperparâmetros do projeto."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# =============================================================================
# Diretórios do repositório
# =============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
FRLL_DIR = RAW_DIR / "frll"
FRLL_MORPHS_DIR = RAW_DIR / "frll_morphs"
MORPHS_RAW_DIR = DATA_DIR / "morphs_raw"
ALIGNED_DIR = DATA_DIR / "aligned"
METADATA_CSV = DATA_DIR / "metadata.csv"

RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORT_DIR = ROOT_DIR / "report"

# =============================================================================
# Reprodutibilidade
# =============================================================================
SEED = 42

# =============================================================================
# Parâmetros de dados e protocolo
# =============================================================================
IMAGE_SIZE = 224
FACE_MARGIN = 40  # margem para recorte facial padronizado (MTCNN)
MORPH_ALPHA = 0.5
TOP_K_SIMILAR = 5  # número de pares mais similares por sujeito para geração de morphs

# Partição estritamente subject-disjoint (60% treino / 20% validação / 20% teste)
SPLIT_RATIOS = {
    "train": 0.60,
    "val": 0.20,
    "test": 0.20,
}

# Convenção de rótulos S-MAD (ISO/IEC 30107-3)
# 0 = bona fide (imagem autêntica), 1 = morph (ataque de apresentação)
LABEL_BONA_FIDE = 0
LABEL_MORPH = 1

# =============================================================================
# Parâmetros de avaliação biométrica e S-MAD
# =============================================================================
# Limiares FMR padrão Frontex/ICAO (1% e 0,1%)
FMR_OPERATING_POINTS = [0.01, 0.001]

# Pontos de operação ISO/IEC 30107-3:
# BPCER_10 -> BPCER @ APCER = 10% (0.10)
# BPCER_20 -> BPCER @ APCER = 5%  (0.05)
APCER_OPERATING_POINTS = {
    "BPCER10": 0.10,
    "BPCER20": 0.05,
}

# Níveis de compressão JPEG para Experimento 3 (Robustez)
JPEG_QUALITIES = [90, 75, 50]
JPEG_AUG_RANGE = (40, 95)

# =============================================================================
# Hiperparâmetros dos modelos S-MAD
# =============================================================================
# 2A: Multi-scale Uniform LBP
LBP_RADII = [1, 2, 3]
LBP_GRID = (4, 4)

# 2C / 2C+: ResNet18
CNN_BATCH_SIZE = 32
CNN_EPOCHS = 25
CNN_LR = 1e-4
CNN_WEIGHT_DECAY = 1e-4
CNN_PATIENCE = 7

# Padrão visual para figuras de publicação (300 DPI)
FIGURE_DPI = 300


def ensure_dirs() -> None:
    """Cria toda a árvore de diretórios do projeto caso ainda não exista."""
    for directory in (
        DATA_DIR,
        RAW_DIR,
        FRLL_DIR,
        FRLL_MORPHS_DIR,
        MORPHS_RAW_DIR,
        ALIGNED_DIR,
        RESULTS_DIR,
        MODELS_DIR,
        TABLES_DIR,
        FIGURES_DIR,
        REPORT_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED) -> None:
    """Fixa seeds globais em Python, NumPy e PyTorch (quando disponível)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
