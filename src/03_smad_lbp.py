"""Task 3 (Experimento 2A): Detector S-MAD de Textura (Multi-scale Uniform LBP + SVM).

Baseado em Raghavendra, Raja & Busch (2016):
- Converte a face alinhada (224x224) para escala de cinza.
- Extrai histogramas de Uniform LBP multi-escala (R in {1, 2, 3}, P = 8R) em grade
  espacial 4x4 (total de 864 features preservando regiões faciais locais).
- Seleciona hiperparâmetros de SVM estritamente na validação (StandardScaler ajustado
  apenas no treino -> zero data leakage).
- Avalia no conjunto de teste limpo (EER, BPCER10, BPCER20, AUC).

Entregáveis:
- `results/models/smad_lbp.joblib`
- `results/tables/scores_lbp.csv`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import local_binary_pattern
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from tqdm import tqdm

from src.config import (
    LBP_GRID,
    LBP_RADII,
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


def extract_lbp_features(
    img_bgr: np.ndarray,
    radii: Tuple[int, ...] | List[int] = LBP_RADII,
    grid: Tuple[int, int] = LBP_GRID,
) -> np.ndarray:
    """Extrai vetor de histogramas de Multi-scale Uniform LBP em grade espacial."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    gh, gw = grid
    cell_h = h // gh
    cell_w = w // gw

    feats: List[np.ndarray] = []
    for radius in radii:
        n_points = 8 * radius
        n_bins = n_points + 2  # padrão 'uniform' no scikit-image
        lbp_map = local_binary_pattern(gray, P=n_points, R=radius, method="uniform")

        for r in range(gh):
            y0 = r * cell_h
            y1 = h if r == gh - 1 else (r + 1) * cell_h
            for c in range(gw):
                x0 = c * cell_w
                x1 = w if c == gw - 1 else (c + 1) * cell_w
                patch = lbp_map[y0:y1, x0:x1]
                hist, _ = np.histogram(patch.ravel(), bins=n_bins, range=(0, n_bins))
                hist = hist.astype(np.float32)
                hist /= hist.sum() + 1e-12
                feats.append(hist)

    return np.concatenate(feats, axis=0)


def extract_lbp_dataset(
    df: pd.DataFrame,
    jpeg_quality: Optional[int] = None,
    desc: str = "Extraindo LBP",
) -> np.ndarray:
    """Extrai matriz de features LBP (N, D) para um DataFrame de amostras."""
    rows = []
    for rel_path in tqdm(df["aligned_path"].tolist(), desc=desc):
        img_bgr = load_image_bgr(ROOT_DIR / rel_path, jpeg_quality=jpeg_quality)
        rows.append(extract_lbp_features(img_bgr))
    return np.vstack(rows).astype(np.float32)


def get_decision_scores(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Retorna scores contínuos (maior = maior evidência de classe 1 / morph)."""
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def main() -> None:
    seed_everything(SEED)
    ensure_dirs()

    df = pd.read_csv(METADATA_CSV)
    # Usa gerador principal + bona fide (desacoplado para futuros geradores externos)
    df = df[df["generator"].isin(["bona_fide", "opencv_delaunay"])].reset_index(drop=True)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    print(
        f"[Experimento 2A — LBP] train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )

    X_train = extract_lbp_dataset(train_df, desc="LBP (train)")
    y_train = train_df["label"].to_numpy(dtype=int)

    X_val = extract_lbp_dataset(val_df, desc="LBP (val)")
    y_val = val_df["label"].to_numpy(dtype=int)

    X_test = extract_lbp_dataset(test_df, desc="LBP (test)")
    y_test = test_df["label"].to_numpy(dtype=int)

    print(f"  Dimensão do vetor LBP: {X_train.shape[1]}")

    # Seleção de hiperparâmetros estritamente na validação (StandardScaler só no train)
    candidates = []
    for c_val in (0.001, 0.01, 0.1, 1.0, 10.0):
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
    for c_val in (0.1, 1.0, 10.0):
        candidates.append(
            (
                f"RBF-SVC(C={c_val})",
                Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        (
                            "clf",
                            SVC(
                                kernel="rbf",
                                C=c_val,
                                class_weight="balanced",
                                random_state=SEED,
                            ),
                        ),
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

    # Avaliação final no conjunto de teste limpo (sem retreinar no val para manter protocolo limpo)
    val_scores_best = get_decision_scores(best_model, X_val)
    test_scores = get_decision_scores(best_model, X_test)
    test_metrics = compute_smad_metrics(y_test, test_scores)

    print(
        f"[Teste Limpo — LBP] EER={test_metrics['EER']*100:.2f}% | "
        f"BPCER10={test_metrics['BPCER10']*100:.2f}% | "
        f"BPCER20={test_metrics['BPCER20']*100:.2f}% | AUC={test_metrics['AUC']:.4f}"
    )

    model_path = MODELS_DIR / "smad_lbp.joblib"
    joblib.dump(
        {
            "model": best_model,
            "model_name": best_name,
            "radii": LBP_RADII,
            "grid": LBP_GRID,
            "val_metrics": best_val_metrics,
            "test_metrics_clean": test_metrics,
        },
        model_path,
    )
    print(f"[Salvo] Modelo LBP: {model_path}")

    # Salva scores de validação e teste
    out_scores = pd.concat(
        [
            val_df[["sample_id", "aligned_path", "label", "split", "generator"]].assign(
                score=val_scores_best, model="LBP+SVM"
            ),
            test_df[["sample_id", "aligned_path", "label", "split", "generator"]].assign(
                score=test_scores, model="LBP+SVM"
            ),
        ],
        ignore_index=True,
    )
    scores_path = TABLES_DIR / "scores_lbp.csv"
    out_scores.to_csv(scores_path, index=False)
    print(f"[Salvo] Scores LBP: {scores_path}")

    summary_path = TABLES_DIR / "metrics_lbp.json"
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
