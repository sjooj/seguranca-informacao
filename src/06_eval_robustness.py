"""Task 6 (Experimento 3): Avaliação de Robustez sob Compressão JPEG e Comparação Final.

Avalia os detectores S-MAD disponíveis exatamente no mesmo conjunto de teste subject-disjoint
em 4 condições de imagem:
  - Clean (PNG)
  - JPEG Q=90
  - JPEG Q=75
  - JPEG Q=50

Por padrão avalia todos os modelos presentes em `results/models/`. Passe `--require-all`
após treinar os checkpoints da ResNet18 na GPU para exigir os 4 modelos completos.

Entregáveis:
- `results/tables/final_comparison.csv`
- `results/tables/final_comparison.md`
- `results/tables/final_comparison.tex`
- `results/tables/robustness_scores_all.csv`
- `results/figures/det_clean.png` (300 DPI)
- `results/figures/det_jpeg50.png` (300 DPI)
- `results/figures/eer_vs_jpeg.png` (300 DPI)
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import (
    FIGURE_DPI,
    FIGURES_DIR,
    JPEG_QUALITIES,
    METADATA_CSV,
    MODELS_DIR,
    SEED,
    TABLES_DIR,
    ensure_dirs,
    seed_everything,
)
from src.metrics import compute_smad_metrics, plot_det_curve

mod_lbp = importlib.import_module("src.03_smad_lbp")
mod_fft = importlib.import_module("src.04_smad_fft")
mod_cnn = importlib.import_module("src.05_smad_cnn")


def load_cnn_checkpoint(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = mod_cnn.build_resnet18(pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model


def format_markdown_table(df: pd.DataFrame) -> str:
    lines = [
        "| Modelo | Condição | EER (%) | BPCER10 (%) | BPCER20 (%) | AUC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['model']} | {r['condition']} | {r['EER']*100:.2f} | "
            f"{r['BPCER10']*100:.2f} | {r['BPCER20']*100:.2f} | {r['AUC']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def format_latex_table(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\caption{Comparação de desempenho dos detectores S-MAD no conjunto de teste (\textit{subject-disjoint}) sob condição limpa (PNG) e compressão JPEG ($Q \in \{90, 75, 50\}$).}",
        r"\label{tab:smad_robustness}",
        r"\normalsize",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Modelo & Condição & EER (\%) $\downarrow$ & $\text{BPCER}_{10}$ (\%) $\downarrow$ & $\text{BPCER}_{20}$ (\%) $\downarrow$ & AUC $\uparrow$ \\",
        r"\midrule",
    ]
    prev_model = None
    for _, r in df.iterrows():
        if prev_model is not None and r["model"] != prev_model:
            lines.append(r"\midrule")
        prev_model = r["model"]
        model_tex = str(r["model"]).replace("_", r"\_")
        cond_tex = str(r["condition"]).replace("_", r"\_")
        lines.append(
            f"{model_tex} & {cond_tex} & {r['EER']*100:.2f} & "
            f"{r['BPCER10']*100:.2f} & {r['BPCER20']*100:.2f} & {r['AUC']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def plot_eer_vs_jpeg(summary_df: pd.DataFrame, output_path: Path) -> None:
    """Gera gráfico comparativo de degradação de EER e AUC vs. Qualidade JPEG."""
    cond_order = ["Clean (PNG)", "JPEG Q=90", "JPEG Q=75", "JPEG Q=50"]
    x_pos = np.arange(len(cond_order))

    styles = {
        "LBP + SVM (2A)": ("o-", "#4C72B0"),
        "2D-FFT (2B)": ("s-", "#55A868"),
        "ResNet18 Limpo (2C)": ("^-", "#C44E52"),
        "ResNet18 JPEG-Aug (2C+)": ("D-", "#8172B3"),
    }

    present_models = [m for m in styles if m in set(summary_df["model"].astype(str))]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    for model_name in present_models:
        fmt, color = styles[model_name]
        sub = summary_df[summary_df["model"] == model_name].set_index("condition").loc[cond_order]
        eers = sub["EER"].to_numpy() * 100.0
        aucs = sub["AUC"].to_numpy()

        ax1.plot(x_pos, eers, fmt, color=color, linewidth=2.2, markersize=7, label=model_name)
        ax2.plot(x_pos, aucs, fmt, color=color, linewidth=2.2, markersize=7, label=model_name)

        for xi, yi in zip(x_pos, eers):
            ax1.annotate(
                f"{yi:.1f}%",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
                color=color,
            )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(cond_order, fontsize=9.5)
    ax1.set_ylabel("Equal Error Rate — EER (%) ↓", fontsize=10.5)
    ax1.set_title("Degradação da EER sob Compressão JPEG", fontsize=11.5, fontweight="bold")
    max_eer_pct = float(summary_df["EER"].max() * 100.0)
    ax1.set_ylim(bottom=-2.0, top=max(max_eer_pct * 1.15, 10.0))
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=8.8)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(cond_order, fontsize=9.5)
    ax2.set_ylabel("ROC-AUC ↑", fontsize=10.5)
    ax2.set_title("ROC-AUC sob Compressão JPEG", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0.45, 1.03)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower left", fontsize=8.8)

    fig.suptitle(
        "Robustez de Detectores S-MAD frente à Compressão JPEG (FRLL, Teste Subject-Disjoint)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def main(require_all: bool = False) -> None:
    seed_everything(SEED)
    ensure_dirs()

    df = pd.read_csv(METADATA_CSV)
    test_df = df[
        (df["split"] == "test") & (df["generator"].isin(["bona_fide", "opencv_delaunay"]))
    ].reset_index(drop=True)
    y_test = test_df["label"].to_numpy(dtype=int)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Carrega os modelos disponíveis
    lbp_path = MODELS_DIR / "smad_lbp.joblib"
    fft_path = MODELS_DIR / "smad_fft.joblib"
    cnn_clean_path = MODELS_DIR / "resnet18_clean.pt"
    cnn_jpeg_path = MODELS_DIR / "resnet18_jpeg_aug.pt"

    lbp_bundle = joblib.load(lbp_path) if lbp_path.exists() else None
    fft_bundle = joblib.load(fft_path) if fft_path.exists() else None
    cnn_clean = load_cnn_checkpoint(cnn_clean_path, device) if cnn_clean_path.exists() else None
    cnn_jpeg = load_cnn_checkpoint(cnn_jpeg_path, device) if cnn_jpeg_path.exists() else None

    missing = []
    if lbp_bundle is None:
        missing.append(str(lbp_path.name))
    if fft_bundle is None:
        missing.append(str(fft_path.name))
    if cnn_clean is None:
        missing.append(str(cnn_clean_path.name))
    if cnn_jpeg is None:
        missing.append(str(cnn_jpeg_path.name))

    if missing:
        msg = f"Modelos ainda não treinados/encontrados em {MODELS_DIR}: {', '.join(missing)}"
        if require_all:
            raise FileNotFoundError(msg)
        print(f"[Aviso] {msg}. Avaliando os modelos já disponíveis...", flush=True)

    if all(m is None for m in (lbp_bundle, fft_bundle, cnn_clean, cnn_jpeg)):
        raise RuntimeError("Nenhum modelo treinado encontrado em results/models/.")

    print(
        f"[Experimento 3 — Robustez JPEG] Avaliando modelos em {len(test_df)} imagens de teste ({device})...",
        flush=True,
    )

    conditions: List[Tuple[str, Optional[int]]] = [("Clean (PNG)", None)] + [
        (f"JPEG Q={q}", q) for q in JPEG_QUALITIES
    ]

    summary_rows: List[dict] = []
    score_records: List[pd.DataFrame] = []
    det_curves_by_cond: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {
        cond_name: {} for cond_name, _ in conditions
    }

    for cond_name, q in conditions:
        print(f"\n--- Condição: {cond_name} ---", flush=True)
        model_scores: Dict[str, np.ndarray] = {}

        if lbp_bundle is not None:
            X_lbp = mod_lbp.extract_lbp_dataset(test_df, jpeg_quality=q, desc=f"LBP [{cond_name}]")
            model_scores["LBP + SVM (2A)"] = mod_lbp.get_decision_scores(lbp_bundle["model"], X_lbp)

        if fft_bundle is not None:
            X_fft = mod_fft.extract_fft_dataset(test_df, jpeg_quality=q, desc=f"FFT [{cond_name}]")
            model_scores["2D-FFT (2B)"] = mod_fft.get_decision_scores(fft_bundle["model"], X_fft)

        if cnn_clean is not None:
            model_scores["ResNet18 Limpo (2C)"] = mod_cnn.predict_cnn_dataset(
                cnn_clean, test_df, device, jpeg_quality=q
            )[0]

        if cnn_jpeg is not None:
            model_scores["ResNet18 JPEG-Aug (2C+)"] = mod_cnn.predict_cnn_dataset(
                cnn_jpeg, test_df, device, jpeg_quality=q
            )[0]

        for model_name, scores in model_scores.items():
            m = compute_smad_metrics(y_test, scores)
            det_curves_by_cond[cond_name][model_name] = (y_test, scores)

            summary_rows.append(
                {
                    "model": model_name,
                    "condition": cond_name,
                    "jpeg_quality": 100 if q is None else q,
                    "EER": round(m["EER"], 6),
                    "BPCER10": round(m["BPCER10"], 6),
                    "BPCER20": round(m["BPCER20"], 6),
                    "AUC": round(m["AUC"], 6),
                }
            )
            score_records.append(
                test_df[["sample_id", "aligned_path", "label", "generator"]].assign(
                    model=model_name,
                    condition=cond_name,
                    jpeg_quality=100 if q is None else q,
                    score=scores,
                )
            )
            print(
                f"  {model_name:24s} -> EER={m['EER']*100:5.2f}% | "
                f"BPCER10={m['BPCER10']*100:5.2f}% | BPCER20={m['BPCER20']*100:5.2f}% | AUC={m['AUC']:.4f}",
                flush=True,
            )

    summary_df = pd.DataFrame(summary_rows)
    model_order = [
        "LBP + SVM (2A)",
        "2D-FFT (2B)",
        "ResNet18 Limpo (2C)",
        "ResNet18 JPEG-Aug (2C+)",
    ]
    cond_order = ["Clean (PNG)"] + [f"JPEG Q={q}" for q in JPEG_QUALITIES]
    summary_df["model"] = pd.Categorical(summary_df["model"], categories=model_order, ordered=True)
    summary_df["condition"] = pd.Categorical(summary_df["condition"], categories=cond_order, ordered=True)
    summary_df = summary_df.sort_values(["model", "condition"]).reset_index(drop=True)

    # Salva tabelas (CSV, Markdown, LaTeX)
    csv_path = TABLES_DIR / "final_comparison.csv"
    md_path = TABLES_DIR / "final_comparison.md"
    tex_path = TABLES_DIR / "final_comparison.tex"
    all_scores_path = TABLES_DIR / "robustness_scores_all.csv"

    summary_df.to_csv(csv_path, index=False)
    md_path.write_text(format_markdown_table(summary_df), encoding="utf-8")
    tex_path.write_text(format_latex_table(summary_df), encoding="utf-8")
    pd.concat(score_records, ignore_index=True).to_csv(all_scores_path, index=False)

    print(f"\n[Salvo] Tabela consolidada CSV: {csv_path}")
    print(f"[Salvo] Tabela Markdown:        {md_path}")
    print(f"[Salvo] Tabela LaTeX:           {tex_path}")

    # Curvas DET comparativas (Clean vs. JPEG Q=50)
    plot_det_curve(
        det_curves_by_cond["Clean (PNG)"],
        FIGURES_DIR / "det_clean.png",
        title="Curva DET — Condição Limpa (PNG, Conjunto de Teste)",
        dpi=FIGURE_DPI,
    )
    plot_det_curve(
        det_curves_by_cond["JPEG Q=50"],
        FIGURES_DIR / "det_jpeg50.png",
        title="Curva DET — Compressão JPEG Q=50 (Conjunto de Teste)",
        dpi=FIGURE_DPI,
    )
    plot_eer_vs_jpeg(summary_df, FIGURES_DIR / "eer_vs_jpeg.png")

    print(f"[Salvo] Curvas DET e gráfico de robustez em: {FIGURES_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 6: Avaliação de robustez S-MAD sob compressão JPEG.")
    parser.add_argument(
        "--require-all",
        action="store_true",
        help="Exige que todos os 4 modelos (incluindo ResNet18 2C/2C+) estejam presentes.",
    )
    args = parser.parse_args()
    main(require_all=args.require_all)
