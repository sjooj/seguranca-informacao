"""Utilitários enxutos de leitura de imagem e compressão JPEG em memória."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def apply_jpeg_compression(img_bgr: np.ndarray, quality: int) -> np.ndarray:
    """Aplica compressão e decodificação JPEG em memória com qualidade Q in [1, 100]."""
    if not (1 <= int(quality) <= 100):
        raise ValueError(f"Qualidade JPEG inválida: {quality}")
    ok, encoded = cv2.imencode(
        ".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    )
    if not ok:
        raise RuntimeError("Falha ao codificar imagem em JPEG.")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("Falha ao decodificar imagem JPEG.")
    return decoded


def load_image_bgr(path: str | Path, jpeg_quality: Optional[int] = None) -> np.ndarray:
    """Lê imagem BGR do disco e aplica compressão JPEG em memória se `jpeg_quality` for dado."""
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Não foi possível ler a imagem: {path}")
    if jpeg_quality is not None:
        img_bgr = apply_jpeg_compression(img_bgr, int(jpeg_quality))
    return img_bgr
