"""Task 5 (Experimentos 2C & 2C+): Detectores S-MAD com Deep Learning (ResNet18).

Pronto para execução acelerada em GPU (CUDA + pin_memory + AMP opcional) ou CPU.
Compara duas variantes com arquitetura, seed e hiperparâmetros idênticos:
- 2C  (`resnet18_clean`): Fine-tuning em imagens PNG limpas (horizontal flip leve).
- 2C+ (`resnet18_jpeg_aug`, Opção 2): Adiciona compressão JPEG estocástica em memória
  (Q ~ U[40, 95], p=0.75) durante o treinamento para ganho de robustez a degradações DCT.

Uso recomendado em máquina com GPU:
    python -m src.05_smad_cnn --device cuda --amp --num-workers 4

Entregáveis:
- `results/models/resnet18_clean.pt`
- `results/models/resnet18_jpeg_aug.pt`
- `results/tables/scores_cnn_clean.csv`
- `results/tables/scores_cnn_jpeg_aug.csv`
- `results/tables/history_cnn.csv`
- `results/tables/metrics_cnn.json`
- `results/figures/cnn_training_curves.png`
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.config import (
    CNN_BATCH_SIZE,
    CNN_EPOCHS,
    CNN_LR,
    CNN_PATIENCE,
    CNN_WEIGHT_DECAY,
    FIGURE_DPI,
    FIGURES_DIR,
    JPEG_AUG_RANGE,
    METADATA_CSV,
    MODELS_DIR,
    ROOT_DIR,
    SEED,
    TABLES_DIR,
    ensure_dirs,
    seed_everything,
)
from src.image_utils import apply_jpeg_compression, load_image_bgr
from src.metrics import compute_smad_metrics

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_resnet18(pretrained: bool = True) -> nn.Module:
    """Constrói ResNet18 pré-treinada com cabeça binária enxuta."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 1),
    )
    return model


class FaceMorphDataset(Dataset):
    """Dataset PyTorch para imagens 224x224 com suporte a JPEG fixo ou estocástico."""

    def __init__(
        self,
        df: pd.DataFrame,
        is_train: bool = False,
        jpeg_aug: bool = False,
        jpeg_aug_prob: float = 0.75,
        fixed_jpeg_quality: Optional[int] = None,
    ) -> None:
        self.paths = [ROOT_DIR / p for p in df["aligned_path"].tolist()]
        self.labels = df["label"].to_numpy(dtype=np.float32)
        self.is_train = is_train
        self.jpeg_aug = jpeg_aug
        self.jpeg_aug_prob = jpeg_aug_prob
        self.fixed_jpeg_quality = fixed_jpeg_quality

        self.normalize = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_bgr = load_image_bgr(self.paths[idx], jpeg_quality=self.fixed_jpeg_quality)

        if self.is_train:
            # Augmentation espacial leve (padrão em faces frontais)
            if random.random() < 0.5:
                img_bgr = cv2.flip(img_bgr, 1)

            # Modificação 2C+: compressão JPEG estocástica Q in [40, 95]
            if self.jpeg_aug and random.random() < self.jpeg_aug_prob:
                q = random.randint(JPEG_AUG_RANGE[0], JPEG_AUG_RANGE[1])
                img_bgr = apply_jpeg_compression(img_bgr, q)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.normalize(img_rgb)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return tensor, label


def _seed_worker(worker_id: int) -> None:
    worker_seed = (SEED + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


@torch.no_grad()
def predict_cnn_dataset(
    model: nn.Module,
    df: pd.DataFrame,
    device: torch.device,
    jpeg_quality: Optional[int] = None,
    batch_size: int = CNN_BATCH_SIZE,
    num_workers: int = 0,
) -> Tuple[np.ndarray, float]:
    """Retorna logits (scores contínuos) e loss média BCE sobre um DataFrame."""
    ds = FaceMorphDataset(df, is_train=False, jpeg_aug=False, fixed_jpeg_quality=jpeg_quality)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    all_logits: List[np.ndarray] = []
    total_loss = 0.0
    total_n = 0

    for x, y in loader:
        x = x.to(device, non_blocking=(device.type == "cuda"))
        y = y.to(device, non_blocking=(device.type == "cuda"))
        logits = model(x).squeeze(1)
        loss = criterion(logits, y)
        total_loss += float(loss.item()) * len(y)
        total_n += len(y)
        all_logits.append(logits.cpu().numpy())

    scores = np.concatenate(all_logits, axis=0).astype(float)
    return scores, total_loss / max(total_n, 1)


def train_variant(
    variant_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    jpeg_aug: bool,
    device: torch.device,
    epochs: int = CNN_EPOCHS,
    batch_size: int = CNN_BATCH_SIZE,
    lr: float = CNN_LR,
    patience: int = CNN_PATIENCE,
    num_workers: int = 0,
    use_amp: bool = False,
) -> Tuple[nn.Module, List[dict], Dict[str, float], np.ndarray, np.ndarray]:
    """Treina ResNet18 (2C ou 2C+) com early stopping monitorando EER na validação."""
    seed_everything(SEED)
    amp_enabled = bool(use_amp and device.type == "cuda")
    print(
        f"\n=== Treinando {variant_name} (jpeg_aug={jpeg_aug}, device={device}, amp={amp_enabled}) ===",
        flush=True,
    )

    train_ds = FaceMorphDataset(train_df, is_train=True, jpeg_aug=jpeg_aug)
    g = torch.Generator()
    g.manual_seed(SEED)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=g,
    )

    model = build_resnet18(pretrained=True).to(device)

    n_pos = float((train_df["label"] == 1).sum())
    n_neg = float((train_df["label"] == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=CNN_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    y_val = val_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)

    best_state = copy.deepcopy(model.state_dict())
    best_eer = float("inf")
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: List[dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(x).squeeze(1)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * len(y)
            n_seen += len(y)

        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)

        val_scores, val_loss = predict_cnn_dataset(
            model, val_df, device=device, batch_size=batch_size, num_workers=num_workers
        )
        val_m = compute_smad_metrics(y_val, val_scores)

        history.append(
            {
                "variant": variant_name,
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_EER": round(val_m["EER"], 5),
                "val_AUC": round(val_m["AUC"], 5),
            }
        )

        improved = (val_m["EER"] < best_eer - 1e-6) or (
            abs(val_m["EER"] - best_eer) <= 1e-6 and val_loss < best_val_loss - 1e-4
        )
        marker = ""
        if improved:
            best_eer = val_m["EER"]
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            marker = " *"
        else:
            epochs_no_improve += 1

        print(
            f"  Época {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_EER={val_m['EER']*100:5.2f}% | "
            f"val_AUC={val_m['AUC']:.4f}{marker}",
            flush=True,
        )

        if epochs_no_improve >= patience and epoch >= min(10, epochs):
            print(
                f"  [Early stopping] Sem melhora há {patience} épocas (melhor época: {best_epoch}).",
                flush=True,
            )
            break

    model.load_state_dict(best_state)
    val_scores_best, _ = predict_cnn_dataset(
        model, val_df, device=device, batch_size=batch_size, num_workers=num_workers
    )
    test_scores, _ = predict_cnn_dataset(
        model, test_df, device=device, batch_size=batch_size, num_workers=num_workers
    )
    test_m = compute_smad_metrics(y_test, test_scores)

    print(
        f"[Teste Limpo — {variant_name}] (melhor época={best_epoch}) "
        f"EER={test_m['EER']*100:.2f}% | BPCER10={test_m['BPCER10']*100:.2f}% | "
        f"BPCER20={test_m['BPCER20']*100:.2f}% | AUC={test_m['AUC']:.4f}",
        flush=True,
    )

    return model, history, test_m, val_scores_best, test_scores


def plot_training_curves(history_df: pd.DataFrame, output_path: Path) -> None:
    """Gera figura 300 DPI com curvas de loss e EER de validação (2C vs. 2C+)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    colors = {"resnet18_clean": "#2E86AB", "resnet18_jpeg_aug": "#D1495B"}
    labels = {
        "resnet18_clean": "ResNet18 (Limpo — 2C)",
        "resnet18_jpeg_aug": "ResNet18 (JPEG-Aug — 2C+)",
    }

    for variant, grp in history_df.groupby("variant"):
        c = colors.get(str(variant), "black")
        lbl = labels.get(str(variant), str(variant))
        ax1.plot(grp["epoch"], grp["train_loss"], linestyle="--", color=c, alpha=0.7, label=f"{lbl} (Treino)")
        ax1.plot(grp["epoch"], grp["val_loss"], linestyle="-", linewidth=2.0, color=c, label=f"{lbl} (Val)")
        ax2.plot(grp["epoch"], grp["val_EER"] * 100.0, marker="o", markersize=4, linewidth=2.0, color=c, label=lbl)

    ax1.set_title("Perda (BCE) por Época", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("BCE Loss")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.2)

    ax2.set_title("EER na Validação por Época", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("EER (%)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5)

    fig.suptitle(
        "Treinamento S-MAD Neural — ResNet18 Limpo vs. JPEG-Augmentation",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA foi solicitado (--device cuda), mas nenhuma GPU CUDA está disponível.")
    return torch.device(device_arg)


def main(
    epochs: int = CNN_EPOCHS,
    batch_size: int = CNN_BATCH_SIZE,
    lr: float = CNN_LR,
    patience: int = CNN_PATIENCE,
    num_workers: int = 0,
    device_arg: str = "auto",
    use_amp: bool = False,
) -> None:
    seed_everything(SEED)
    ensure_dirs()

    df = pd.read_csv(METADATA_CSV)
    df = df[df["generator"].isin(["bona_fide", "opencv_delaunay"])].reset_index(drop=True)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    device = resolve_device(device_arg)
    if device.type == "cuda":
        print(f"[GPU] Usando {torch.cuda.get_device_name(0)}", flush=True)

    all_history: List[dict] = []
    summaries: Dict[str, dict] = {}

    for variant_name, use_jpeg_aug, pretty_name in (
        ("resnet18_clean", False, "ResNet18-Clean"),
        ("resnet18_jpeg_aug", True, "ResNet18-JPEG-Aug"),
    ):
        model, history, test_m, val_scores, test_scores = train_variant(
            variant_name=variant_name,
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            jpeg_aug=use_jpeg_aug,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            patience=patience,
            num_workers=num_workers,
            use_amp=use_amp,
        )
        all_history.extend(history)
        summaries[variant_name] = test_m

        ckpt_path = MODELS_DIR / f"{variant_name}.pt"
        torch.save(
            {
                "variant": variant_name,
                "jpeg_aug": use_jpeg_aug,
                "state_dict": model.state_dict(),
                "test_metrics_clean": test_m,
            },
            ckpt_path,
        )
        print(f"[Salvo] Checkpoint: {ckpt_path}", flush=True)

        scores_df = pd.concat(
            [
                val_df[["sample_id", "aligned_path", "label", "split", "generator"]].assign(
                    score=val_scores, model=pretty_name
                ),
                test_df[["sample_id", "aligned_path", "label", "split", "generator"]].assign(
                    score=test_scores, model=pretty_name
                ),
            ],
            ignore_index=True,
        )
        scores_path = TABLES_DIR / f"scores_cnn_{'clean' if not use_jpeg_aug else 'jpeg_aug'}.csv"
        scores_df.to_csv(scores_path, index=False)
        print(f"[Salvo] Scores: {scores_path}", flush=True)

    history_df = pd.DataFrame(all_history)
    history_df.to_csv(TABLES_DIR / "history_cnn.csv", index=False)

    (TABLES_DIR / "metrics_cnn.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )

    plot_training_curves(history_df, FIGURES_DIR / "cnn_training_curves.png")
    print(f"[Salvo] Curvas de treinamento: {FIGURES_DIR / 'cnn_training_curves.png'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 5: Treinamento ResNet18 Clean (2C) vs. JPEG-Aug (2C+).")
    parser.add_argument("--epochs", type=int, default=CNN_EPOCHS, help="Número máximo de épocas.")
    parser.add_argument("--batch-size", type=int, default=CNN_BATCH_SIZE, help="Tamanho do batch.")
    parser.add_argument("--lr", type=float, default=CNN_LR, help="Taxa de aprendizado inicial.")
    parser.add_argument("--patience", type=int, default=CNN_PATIENCE, help="Paciência do early stopping.")
    parser.add_argument("--num-workers", type=int, default=0, help="Workers do DataLoader (ex.: 4 em Linux/GPU).")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true", help="Ativa mixed precision (AMP) quando em CUDA.")
    args = parser.parse_args()
    main(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        num_workers=args.num_workers,
        device_arg=args.device,
        use_amp=args.amp,
    )
