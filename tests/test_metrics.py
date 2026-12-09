"""Testes unitários para src/metrics.py (ISO/IEC 30107-3, 20059 e MMPMR)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.metrics import (
    compute_bpcer_at_apcer,
    compute_eer,
    compute_fmr,
    compute_fnmr,
    compute_mmpmr,
    compute_smad_metrics,
    compute_threshold_at_fmr,
    plot_det_curve,
)


def test_perfect_separation() -> None:
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 100 + [1] * 100)
    y_score = np.concatenate([rng.uniform(0.0, 0.3, 100), rng.uniform(0.7, 1.0, 100)])

    metrics = compute_smad_metrics(y_true, y_score)
    assert np.isclose(metrics["EER"], 0.0, atol=1e-9)
    assert np.isclose(metrics["BPCER10"], 0.0, atol=1e-9)
    assert np.isclose(metrics["BPCER20"], 0.0, atol=1e-9)
    assert np.isclose(metrics["AUC"], 1.0, atol=1e-9)
    assert np.isclose(compute_bpcer_at_apcer(y_true, y_score, 0.0), 0.0, atol=1e-9)


def test_random_scores() -> None:
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 5000 + [1] * 5000)
    y_score = rng.uniform(0.0, 1.0, 10000)

    metrics = compute_smad_metrics(y_true, y_score)
    assert abs(metrics["EER"] - 0.5) < 0.025
    assert abs(metrics["AUC"] - 0.5) < 0.025
    # Para scores aleatórios, APCER + BPCER ~ 1 => BPCER@10% ~ 0.90, BPCER@5% ~ 0.95
    assert abs(metrics["BPCER10"] - 0.90) < 0.03
    assert abs(metrics["BPCER20"] - 0.95) < 0.03


def test_inverted_scores() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1])

    eer, _ = compute_eer(y_true, y_score)
    assert np.isclose(eer, 1.0, atol=1e-9)


def test_biometric_fmr_fnmr_mmpmr() -> None:
    impostors = np.linspace(0.0, 1.0, 1001)
    tau = compute_threshold_at_fmr(impostors, target_fmr=0.01)
    assert np.isclose(tau, 0.99, atol=1e-6)
    assert abs(compute_fmr(impostors, tau) - 0.01) < 0.002

    genuines = np.array([0.995, 0.992, 0.95, 0.90])
    assert np.isclose(compute_fnmr(genuines, tau), 0.5)

    # 4 morphs: pares (0.995, 0.991)->ok, (0.995, 0.50)->fail, (0.50, 0.995)->fail, (1.0, 0.99)->ok
    mmpmr = compute_mmpmr(
        morph_scores_a=[0.995, 0.995, 0.50, 1.0],
        morph_scores_b=[0.991, 0.50, 0.995, 0.99],
        threshold=tau,
    )
    assert np.isclose(mmpmr, 0.5)


def test_plot_det_curve(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    y_true = np.array([0] * 100 + [1] * 100)
    s_good = np.concatenate([rng.normal(-1.0, 0.7, 100), rng.normal(1.0, 0.7, 100)])
    s_weak = np.concatenate([rng.normal(-0.3, 1.0, 100), rng.normal(0.3, 1.0, 100)])

    out = tmp_path / "det_test.png"
    plot_det_curve({"Modelo Forte": (y_true, s_good), "Modelo Fraco": (y_true, s_weak)}, out)
    assert out.exists() and out.stat().st_size > 1000


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        compute_eer([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        compute_eer([0, 1], [0.1, np.nan])
    with pytest.raises(ValueError):
        compute_bpcer_at_apcer([0, 1], [0.1, 0.9], target_apcer=1.5)
