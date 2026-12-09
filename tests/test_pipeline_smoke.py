"""Testes smoke (sem GPU) para validar dataset, CNN (Task 5), robustez (Task 6) e split."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import METADATA_CSV

mod_cnn = importlib.import_module("src.05_smad_cnn")
mod_rob = importlib.import_module("src.06_eval_robustness")


@pytest.mark.skipif(not METADATA_CSV.exists(), reason="metadata.csv ainda não foi gerado.")
def test_metadata_subject_disjoint() -> None:
    df = pd.read_csv(METADATA_CSV, dtype={"subject_a": str, "subject_b": str})
    splits = {}
    for s, grp in df.groupby("split"):
        subjs = set(grp["subject_a"].dropna()) | set(grp["subject_b"].dropna())
        subjs.discard("")
        splits[s] = subjs
    assert len(splits["train"] & splits["val"]) == 0
    assert len(splits["train"] & splits["test"]) == 0
    assert len(splits["val"] & splits["test"]) == 0


@pytest.mark.skipif(not METADATA_CSV.exists(), reason="metadata.csv ainda não foi gerado.")
def test_cnn_dataset_forward_backward_and_checkpoint(tmp_path: Path) -> None:
    df = pd.read_csv(METADATA_CSV)
    # 2 bona fide + 2 morphs
    sub = pd.concat(
        [df[df["label"] == 0].head(2), df[df["label"] == 1].head(2)],
        ignore_index=True,
    )

    ds_aug = mod_cnn.FaceMorphDataset(sub, is_train=True, jpeg_aug=True, jpeg_aug_prob=1.0)
    x0, y0 = ds_aug[0]
    assert x0.shape == (3, 224, 224)
    assert y0.dtype == torch.float32

    device = torch.device("cpu")
    model = mod_cnn.build_resnet18(pretrained=False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    crit = torch.nn.BCEWithLogitsLoss()

    batch_x = torch.stack([ds_aug[i][0] for i in range(4)])
    batch_y = torch.stack([ds_aug[i][1] for i in range(4)])

    logits = model(batch_x).squeeze(1)
    assert logits.shape == (4,)
    loss = crit(logits, batch_y)
    loss.backward()
    opt.step()

    ckpt = tmp_path / "resnet18_smoke.pt"
    torch.save({"state_dict": model.state_dict()}, ckpt)
    reloaded = mod_rob.load_cnn_checkpoint(ckpt, device)
    scores, val_loss = mod_cnn.predict_cnn_dataset(reloaded, sub, device, jpeg_quality=50, batch_size=4)
    assert scores.shape == (4,)
    assert np.all(np.isfinite(scores))
    assert np.isfinite(val_loss)
