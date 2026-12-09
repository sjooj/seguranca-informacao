"""Task 4 (Experimento 2B): Detector S-MAD no Domínio da Frequência (2D-FFT + SVM/RF).

Extrai o perfil azimutal 1D do espectro de potência logarítmico 2D (com janela de Hann
para evitar vazamento espectral nas bordas) e compara classificadores SVM (RBF/Linear)
e Random Forest na validação.

Entregáveis:
- `results/models/smad_fft.joblib`
- `results/tables/scores_fft.csv`
- `results/figures/fft_radial_profile.png` (300 DPI — comparativo físico Bona Fide vs. Morph)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal.windows import hann
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from tqdm import tqdm

from src.config import (
    FIGURE_DPI,
    FIGURES_DIR,
    IMAGE_SIZE,
    LABEL_BONA_FIDE,
    LABEL_MORPH,
    METADATA_CSV,
    MODELS_DIR,
    ROOT_DIR,
    SEED,
    TABLES_DIR,
    ensure_dirs,
    seed_everything,
)
from src.image_utils import load_image_bgr
from src.metrics import compute_smad_metrics

# Cache da janela de Hann 2D e da grade de raios para tamanho padrão (224x224)
_CACHE_SHAPE = None
_HANN_2D = None
_RADIAL_BINS = None
_MAX_RADIUS = None


def _get_fft_helpers(h: int, w: int):
    global _CACHE_SHAPE, _HANN_2D, _RADIAL_BINS, _MAX_RADIUS
    if _CACHE_SHAPE != (h, w):
        wy = hann(h, sym=False)
        wx = hann(w, sym=False)
        _HANN_2D = np.outer(wy, wx).astype(np.float32)

        cy, cx = h // 2, w // 2
        y, x = np.ogrid[:h, :w]
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        _RADIAL_BINS = r.astype(np.int32)
        _MAX_RADIUS = min(cy, cx)  # 112 para imagem 224x224
        _CACHE_SHAPE = (h, w)
    return _HANN_2D, _RADIAL_BINS, _MAX_RADIUS


def extract_fft_radial_profile(img_bgr: np.ndarray) -> np.ndarray:
    """Extrai o perfil azimutal 1D do espectro de potência logarítmico 2D."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    win_2d, r_bins, max_r = _get_fft_helpers(h, w)

    # Remove componente DC médio e aplica janela de Hann 2D
    centered = (gray - float(np.mean(gray))) * win_2d
    fft_shift = np.fft.fftshift(np.fft.fft2(centered))
    log_power = np.log1p(np.abs(fft_shift) ** 2)

    # Média azimutal em anéis concêntricos de raio 0 .. max_r-1
    flat_bins = r_bins.ravel()
    flat_vals = log_power.ravel()
    mask = flat_bins < max_r

    sums = np.bincount(flat_bins[mask], weights=flat_vals[mask], minlength=max_r)
    counts = np.bincount(flat_bins[mask], minlength=max_r)
    profile = sums / np.maximum(counts, 1)
    return profile.astype(np.float32)


def extract_fft_dataset(
    df: pd.DataFrame,
    jpeg_quality: Optional[int] = None,
    desc: str = "Extraindo 2D-FFT",
) -> np.ndarray:
    """Extrai matriz (N, 112) de perfis azimutais da 2D-FFT."""
    rows = []
    for rel_path in tqdm(df["aligned_path"].tolist(), desc=desc):
        img_bgr = load_image_bgr(ROOT_DIR / rel_path, jpeg_quality=jpeg_quality)
        rows.append(extract_fft_radial_profile(img_bgr))
    return np.vstack(rows).astype(np.float32)


def get_decision_scores(model: Pipeline, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def plot_fft_radial_profile(
    X_all: np.ndarray,
    y_all: np.ndarray,
    output_path: Path,
) -> None:
    """Gera figura comparativa do perfil espectral radial (Bona Fide vs. Morph)."""
    bf = X_all[y_all == LABEL_BONA_FIDE]
    mp = X_all[y_all == LABEL_MORPH]

    freqs = np.arange(1, X_all.shape[1])  # ignora r=0 (DC)
    bf_mean, bf_std = bf[:, 1:].mean(axis=0), bf[:, 1:].std(axis=0)
    mp_mean, mp_std = mp[:, 1:].mean(axis=0), mp[:, 1:].std(axis=0)
    diff = mp_mean - bf_mean

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2]}
    )

    ax1.plot(freqs, bf_mean, color="#2E86AB", linewidth=2.2, label="Bona Fide (média ± 1σ)")
    ax1.fill_between(freqs, bf_mean - bf_std, bf_mean + bf_std, color="#2E86AB", alpha=0.18)

    ax1.plot(freqs, mp_mean, color="#D1495B", linewidth=2.2, label="Morph (média ± 1σ)")
    ax1.fill_between(freqs, mp_mean - mp_std, mp_mean + mp_std, color="#D1495B", alpha=0.18)

    ax1.set_ylabel("Log-Potência Espectral Média", fontsize=10.5)
    ax1.set_title(
        "Perfil Azimutal da 2D-FFT — Assinatura de Frequência (Bona Fide vs. Morph)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=9.5)

    # Painel inferior: diferença (Morph - Bona Fide) evidenciando atenuação de alta frequência
    ax2.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
    ax2.plot(freqs, diff, color="#7A3B69", linewidth=2.0, label="Δ = Morph − Bona Fide")
    ax2.fill_between(freqs, 0.0, diff, where=(diff < 0), color="#D1495B", alpha=0.22)
    ax2.fill_between(freqs, 0.0, diff, where=(diff >= 0), color="#2E86AB", alpha=0.22)
    ax2.set_xlabel("Frequência Espacial Radial (ciclos / 224 px)", fontsize=10.5)
    ax2.set_ylabel("Δ Log-Potência", fontsize=10.5)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", fontsize=9.0)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    seed_everything(SEED)
    ensure_dirs()

    df = pd.read_csv(METADATA_CSV)
    df = df[df["generator"].isin(["bona_fide", "opencv_delaunay"])].reset_index(drop=True)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    print(
        f"[Experimento 2B — 2D-FFT] train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )

    X_train = extract_fft_dataset(train_df, desc="2D-FFT (train)")
    y_train = train_df["label"].to_numpy(dtype=int)

    X_val = extract_fft_dataset(val_df, desc="2D-FFT (val)")
    y_val = val_df["label"].to_numpy(dtype=int)

    X_test = extract_fft_dataset(test_df, desc="2D-FFT (test)")
    y_test = test_df["label"].to_numpy(dtype=int)

    print(f"  Dimensão do perfil radial 2D-FFT: {X_train.shape[1]}")

    # Figura explicativa usando o conjunto de treino (análise exploratória sem vazar o teste)
    fig_path = FIGURES_DIR / "fft_radial_profile.png"
    plot_fft_radial_profile(X_train, y_train, fig_path)
    print(f"[Salvo] Figura espectral 2D-FFT: {fig_path}")

    candidates = []
    for c_val in (0.01, 0.1, 1.0, 10.0, 50.0):
        candidates.append(
            (
                f"RBF-SVC(C={c_val})",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", SVC(kernel="rbf", C=c_val, class_weight="balanced", random_state=SEED)),
                    ]
                ),
            )
        )
    for c_val in (0.01, 0.1, 1.0, 10.0):
        candidates.append(
            (
                f"LinearSVC(C={c_val})",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            LinearSVC(
                                C=c_val,
                                class_weight="balanced",
                                max_iter=20000,
                                random_state=SEED,
                            ),
                        ),
                    ]
                ),
            )
        )
    for depth in (None, 8, 12):
        candidates.append(
            (
                f"RF(depth={depth})",
                Pipeline(
                    [
                        (
                            "clf",
                            RandomForestClassifier(
                                n_estimators=400,
                                max_depth=depth,
                                class_weight="balanced",
                                random_state=SEED,
                                n_jobs=-1,
                            ),
                        )
                    ]
                ),
            )
        )

    best_name = ""
    best_model: Optional[Pipeline] = None
    best_val_metrics = None

    for name, pipe in candidates:
        pipe.fit(X_train, y_train)
        val_scores = get_decision_scores(pipe, X_val)
        m = compute_smad_metrics(y_val, val_scores)
        print(
            f"  [Val] {name:18s} -> EER={m['EER']*100:5.2f}% | "
            f"BPCER10={m['BPCER10']*100:5.2f}% | BPCER20={m['BPCER20']*100:5.2f}% | AUC={m['AUC']:.4f}"
        )
        if best_val_metrics is None or (
            (m["EER"] < best_val_metrics["EER"] - 1e-9)
            or (
                abs(m["EER"] - best_val_metrics["EER"]) <= 1e-9
                and m["AUC"] > best_val_metrics["AUC"]
            )
        ):
            best_name = name
            best_model = pipe
            best_val_metrics = m

    assert best_model is not None and best_val_metrics is not None
    print(f"\n[Selecionado na validação] {best_name} (Val EER={best_val_metrics['EER']*100:.2f}%)")

    val_scores_best = get_decision_scores(best_model, X_val)
    test_scores = get_decision_scores(best_model, X_test)
    test_metrics = compute_smad_metrics(y_test, test_scores)

    print(
        f"[Teste Limpo — 2D-FFT] EER={test_metrics['EER']*100:.2f}% | "
        f"BPCER10={test_metrics['BPCER10']*100:.2f}% | "
        f"BPCER20={test_metrics['BPCER20']*100:.2f}% | AUC={test_metrics['AUC']:.4f}"
    )

    model_path = MODELS_DIR / "smad_fft.joblib"
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "image_size": IMAGE_SIZE,
            "val_metrics": best_val_metrics,
            "test_metrics_clean": test_metrics,
        },
        model_path,
    )
    print(f"[Salvo] Modelo 2D-FFT: {model_path}")

    out_scores = pd.concat(
        [
            val_df[["sample_id", "aligned_path", "label", "split", "generator"]].assign(
                score=val_scores_best, model="2D-FFT"
            ),
            test_df[["sample_id", "aligned_path", "label", "split", "generator"]].assign(
                score=test_scores, model="2D-FFT"
            ),
        ],
        ignore_index=True,
    )
    scores_path = TABLES_DIR / "scores_fft.csv"
    out_scores.to_csv(scores_path, index=False)
    print(f"[Salvo] Scores 2D-FFT: {scores_path}")

    summary_path = TABLES_DIR / "metrics_fft.json"
    summary_path.write_text(
        json.dumps(
            {
                "selected_config": best_name,
                "feature_dim": int(X_train.shape[1]),
                "val": best_val_metrics,
                "test_clean": test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
