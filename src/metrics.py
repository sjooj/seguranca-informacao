"""Métricas padronizadas para vulnerabilidade biométrica e detecção S-MAD.

Conformidade com:
- ISO/IEC 30107-3 e ISO/IEC 20059 (APCER/MACER, BPCER, EER, BPCER_10, BPCER_20, curvas DET).
- Scherhag et al. (2017) (FMR, FNMR e MMPMR para avaliação de vulnerabilidade a morphing).

Convenções adotadas:
- Em S-MAD: `y_true == 0` indica *bona fide* e `y_true == 1` indica *morph* (ataque).
  Scores maiores indicam maior probabilidade de ser ataque (*morph*).
- Em verificação biométrica: scores maiores indicam maior similaridade (ex.: cosseno).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve


def _roc_apcer_bpcer(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calcula pares (APCER, BPCER, thresholds) a partir da curva ROC.

    Com pos_label=1 (morph):
      - BPCER = FPR (bona fide classificado como morph)
      - APCER = FNR = 1 - TPR (morph classificado como bona fide)
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_score_arr = np.asarray(y_score, dtype=float)

    if y_true_arr.shape != y_score_arr.shape:
        raise ValueError("y_true e y_score devem ter o mesmo formato.")
    if not np.all(np.isfinite(y_score_arr)):
        raise ValueError("y_score contém valores não finitos (NaN ou Inf).")
    if len(np.unique(y_true_arr)) < 2:
        raise ValueError("y_true precisa conter ambas as classes (0 e 1).")

    fpr, tpr, thresholds = roc_curve(
        y_true_arr, y_score_arr, pos_label=1, drop_intermediate=False
    )
    bpcer = fpr
    apcer = 1.0 - tpr
    return apcer, bpcer, thresholds


def compute_eer(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> Tuple[float, float]:
    """Calcula a Equal Error Rate (EER) e o limiar aproximado correspondente.

    Usa interpolação linear exata no cruzamento onde APCER == BPCER.
    """
    apcer, bpcer, thresholds = _roc_apcer_bpcer(y_true, y_score)

    # diff(i) = BPCER(i) - APCER(i) começa <= 0 (em threshold=+inf: BPCER=0, APCER=1)
    # e termina >= 0 (em threshold=-inf: BPCER=1, APCER=0).
    diff = bpcer - apcer

    # Caso exato (inclui separação perfeita onde BPCER=0 e APCER=0)
    exact_idx = np.where(np.isclose(diff, 0.0, atol=1e-12))[0]
    if len(exact_idx) > 0:
        idx = int(exact_idx[0])
        eer = float(0.5 * (apcer[idx] + bpcer[idx]))
        thresh = float(thresholds[idx])
        return eer, thresh

    # Encontra o segmento onde diff muda de sinal (< 0 para > 0)
    idx_pos = int(np.argmax(diff > 0))
    idx_neg = max(idx_pos - 1, 0)

    d0, d1 = diff[idx_neg], diff[idx_pos]
    if np.isclose(d1, d0):
        alpha = 0.0
    else:
        alpha = float(-d0 / (d1 - d0))

    eer = float(bpcer[idx_neg] + alpha * (bpcer[idx_pos] - bpcer[idx_neg]))
    t0 = thresholds[idx_neg]
    t1 = thresholds[idx_pos]
    if np.isfinite(t0) and np.isfinite(t1):
        thresh = float(t0 + alpha * (t1 - t0))
    else:
        thresh = float(t1 if np.isfinite(t1) else t0)

    return eer, thresh


def compute_bpcer_at_apcer(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
    target_apcer: float,
) -> float:
    """Calcula o BPCER em um nível operacional alvo de APCER (ex.: 0.10 ou 0.05).

    Agrupa empates de APCER mantendo o menor BPCER (fronteira ótima da curva DET)
    e interpola linearmente sobre APCER crescente.
    """
    if not (0.0 <= target_apcer <= 1.0):
        raise ValueError("target_apcer deve estar no intervalo [0, 1].")

    apcer, bpcer, _ = _roc_apcer_bpcer(y_true, y_score)

    # Ordena por APCER crescente e, para cada APCER único, pega o mínimo BPCER
    unique_apcer = np.unique(apcer)
    min_bpcer = np.array(
        [np.min(bpcer[np.isclose(apcer, a, atol=1e-12)]) for a in unique_apcer],
        dtype=float,
    )

    return float(np.interp(target_apcer, unique_apcer, min_bpcer))


def compute_smad_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_score: Sequence[float] | np.ndarray,
) -> Dict[str, float]:
    """Calcula o pacote completo de métricas S-MAD (ISO/IEC 30107-3 & 20059)."""
    eer, eer_threshold = compute_eer(y_true, y_score)
    bpcer10 = compute_bpcer_at_apcer(y_true, y_score, target_apcer=0.10)
    bpcer20 = compute_bpcer_at_apcer(y_true, y_score, target_apcer=0.05)
    auc = float(roc_auc_score(y_true, y_score))

    return {
        "EER": eer,
        "EER_threshold": eer_threshold,
        "BPCER10": bpcer10,
        "BPCER20": bpcer20,
        "AUC": auc,
    }


def compute_threshold_at_fmr(
    impostor_scores: Sequence[float] | np.ndarray,
    target_fmr: float,
) -> float:
    """Calibra o limiar biométrico tau sobre scores de impostores para um FMR alvo."""
    if not (0.0 < target_fmr < 1.0):
        raise ValueError("target_fmr deve estar estritamente entre 0 e 1.")
    imp = np.asarray(impostor_scores, dtype=float)
    if imp.size == 0:
        raise ValueError("impostor_scores não pode ser vazio.")
    return float(np.quantile(imp, 1.0 - target_fmr))


def compute_fnmr(
    genuine_scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> float:
    """Calcula False Non-Match Rate (fração de genuínos abaixo do limiar)."""
    gen = np.asarray(genuine_scores, dtype=float)
    if gen.size == 0:
        raise ValueError("genuine_scores não pode ser vazio.")
    return float(np.mean(gen < threshold))


def compute_fmr(
    impostor_scores: Sequence[float] | np.ndarray,
    threshold: float,
) -> float:
    """Calcula False Match Rate empírica (fração de impostores >= limiar)."""
    imp = np.asarray(impostor_scores, dtype=float)
    if imp.size == 0:
        raise ValueError("impostor_scores não pode ser vazio.")
    return float(np.mean(imp >= threshold))


def compute_mmpmr(
    morph_scores_a: Sequence[float] | np.ndarray,
    morph_scores_b: Sequence[float] | np.ndarray,
    threshold: float,
) -> float:
    """Calcula a Mated Morph Presentation Match Rate (Scherhag et al., 2017).

    Um ataque de morph M(A, B) é bem-sucedido no limiar tau se e somente se
    ambos os progenitores A e B são aceitos pelo sistema biométrico:
        min(sim(M, probe_A), sim(M, probe_B)) >= tau.
    """
    scores_a = np.asarray(morph_scores_a, dtype=float)
    scores_b = np.asarray(morph_scores_b, dtype=float)
    if scores_a.shape != scores_b.shape or scores_a.size == 0:
        raise ValueError("morph_scores_a e morph_scores_b devem ter mesmo tamanho (> 0).")
    min_scores = np.minimum(scores_a, scores_b)
    return float(np.mean(min_scores >= threshold))


def plot_det_curve(
    curves: Mapping[str, Tuple[Sequence[int] | np.ndarray, Sequence[float] | np.ndarray]],
    output_path: str | Path,
    title: str = "Curva DET — Comparação S-MAD",
    dpi: int = 300,
) -> None:
    """Plota uma ou mais curvas DET (APCER vs. BPCER em escala normal-desvio).

    Args:
        curves: dicionário `{nome_do_modelo: (y_true, y_score)}`.
        output_path: caminho do arquivo de saída (.png / .pdf).
        title: título do gráfico.
        dpi: resolução em DPI para publicação.
    """
    ticks = np.array([0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.50])
    tick_labels = ["0.5", "1", "2", "5", "10", "20", "40", "50"]
    tick_positions = norm.ppf(ticks)

    eps = 1e-4  # evita +/-inf no norm.ppf em taxas 0% ou 100%

    fig, ax = plt.subplots(figsize=(6.5, 6.0))

    for label, (y_true, y_score) in curves.items():
        apcer, bpcer, _ = _roc_apcer_bpcer(y_true, y_score)
        eer, _ = compute_eer(y_true, y_score)
        x = norm.ppf(np.clip(apcer, eps, 1.0 - eps))
        y = norm.ppf(np.clip(bpcer, eps, 1.0 - eps))
        ax.plot(x, y, linewidth=2.0, label=f"{label} (EER = {eer * 100:.2f}%)")

    # Linha diagonal EER (APCER == BPCER)
    lim_min, lim_max = norm.ppf(0.003), norm.ppf(0.60)
    ax.plot([lim_min, lim_max], [lim_min, lim_max], linestyle="--", color="gray", linewidth=1.0, label="EER (APCER = BPCER)")

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(tick_positions)
    ax.set_yticklabels(tick_labels)
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)

    ax.set_xlabel("APCER / MACER (%)", fontsize=11)
    ax.set_ylabel("BPCER (%)", fontsize=11)
    ax.set_title(title, fontsize=12)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", fontsize=9)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


if __name__ == "__main__":
    # Autoteste rápido de sanidade
    rng = np.random.default_rng(42)

    # 1. Separação perfeita
    y_perf = np.array([0] * 100 + [1] * 100)
    s_perf = np.concatenate([rng.uniform(0.0, 0.3, 100), rng.uniform(0.7, 1.0, 100)])
    m_perf = compute_smad_metrics(y_perf, s_perf)
    assert np.isclose(m_perf["EER"], 0.0), f"Esperado EER=0.0, obtido {m_perf['EER']}"
    assert np.isclose(m_perf["BPCER10"], 0.0)
    assert np.isclose(m_perf["BPCER20"], 0.0)
    assert np.isclose(m_perf["AUC"], 1.0)

    # 2. Scores aleatórios (EER ~ 0.5, AUC ~ 0.5)
    y_rand = np.array([0] * 5000 + [1] * 5000)
    s_rand = rng.uniform(0.0, 1.0, 10000)
    m_rand = compute_smad_metrics(y_rand, s_rand)
    assert abs(m_rand["EER"] - 0.5) < 0.03, f"Esperado EER~0.5, obtido {m_rand['EER']}"
    assert abs(m_rand["AUC"] - 0.5) < 0.03

    # 3. MMPMR sintético
    mmpmr = compute_mmpmr([0.8, 0.7, 0.3, 0.9], [0.75, 0.4, 0.8, 0.85], threshold=0.6)
    assert np.isclose(mmpmr, 0.5), f"Esperado MMPMR=0.5, obtido {mmpmr}"

    print("Autoteste src/metrics.py OK:", {"perfect": m_perf, "random_eer": round(m_rand["EER"], 4), "mmpmr": mmpmr})
