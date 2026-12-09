"""Task 1: Aquisição do FRLL, geração de morphs, recorte facial e split subject-disjoint.

Pipeline reprodutível e desacoplado:
1. Baixa (se necessário) e extrai o Face Research Lab London Set (FRLL, CC BY 4.0) do Figshare.
2. Cria partição estritamente *subject-disjoint* (60% treino / 20% validação / 20% teste),
   estratificada por gênero (seed=42).
3. Extrai embeddings faciais (FaceNet / InceptionResnetV1 pré-treinado em VGGFace2) das faces
   neutras para selecionar os pares mais similares do mesmo gênero dentro de cada split.
4. Gera imagens morph (alpha=0.5) via triangulação de Delaunay + warp afim OpenCV sobre os
   189 landmarks oficiais (.tem) do FRLL + 8 pontos de borda.
5. (Opcional) Indexa morphs externos em `data/raw/frll_morphs/` caso fornecidos posteriormente.
6. Detecta e recorta todas as faces (bona fide e morphs) de forma padronizada (224x224, PNG
   sem perdas, preservando aspect ratio 1:1) via MTCNN.
7. Valida rigorosamente a ausência de vazamento de identidade entre splits e salva:
   - `data/metadata.csv`
   - `results/figures/sample_morphs.png` (grade visual para inspeção e artigo)
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
from PIL import Image
from scipy.spatial import Delaunay
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.config import (
    ALIGNED_DIR,
    FIGURE_DPI,
    FIGURES_DIR,
    FRLL_DIR,
    FRLL_MORPHS_DIR,
    IMAGE_SIZE,
    LABEL_BONA_FIDE,
    LABEL_MORPH,
    METADATA_CSV,
    MORPH_ALPHA,
    MORPHS_RAW_DIR,
    SEED,
    SPLIT_RATIOS,
    TOP_K_SIMILAR,
    ensure_dirs,
    seed_everything,
)

# URLs oficiais do FRLL v5 (DOI: 10.6084/m9.figshare.5047666.v5, licença CC BY 4.0)
FRLL_FIGSHARE_FILES = {
    "london_faces_info.csv": "https://ndownloader.figshare.com/files/27397184",
    "neutral_front.zip": "https://ndownloader.figshare.com/files/8541961",
    "smiling_front.zip": "https://ndownloader.figshare.com/files/8541964",
}


def download_and_extract_frll() -> Tuple[Path, Path, Path]:
    """Garante o download e a extração limpa do FRLL em `data/raw/frll/`."""
    ensure_dirs()
    for filename, url in FRLL_FIGSHARE_FILES.items():
        dest = FRLL_DIR / filename
        if not dest.exists():
            print(f"[Download] Baixando {filename} do Figshare...")
            with requests.get(url, stream=True, timeout=180) as resp:
                resp.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

    for folder_name in ("neutral_front", "smiling_front"):
        target_dir = FRLL_DIR / folder_name
        zip_path = FRLL_DIR / f"{folder_name}.zip"
        if not target_dir.exists() or not any(target_dir.glob("*.jpg")):
            target_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Extract] Extraindo {zip_path.name}...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                for member in zf.namelist():
                    if member.startswith("__MACOSX") or member.endswith("/") or ".DS_Store" in member:
                        continue
                    fname = Path(member).name
                    if not fname or fname.startswith("._"):
                        continue
                    out_path = target_dir / fname
                    with zf.open(member) as src_f, open(out_path, "wb") as dst_f:
                        dst_f.write(src_f.read())

    return (
        FRLL_DIR / "london_faces_info.csv",
        FRLL_DIR / "neutral_front",
        FRLL_DIR / "smiling_front",
    )


def parse_tem_landmarks(tem_path: Path) -> np.ndarray:
    """Lê os 189 landmarks (x, y) de um arquivo `.tem` do FRLL."""
    lines = tem_path.read_text(encoding="utf-8").strip().splitlines()
    n_points = int(lines[0].strip())
    coords = []
    for line in lines[1 : 1 + n_points]:
        parts = line.strip().split()
        coords.append((float(parts[0]), float(parts[1])))
    pts = np.asarray(coords, dtype=np.float32)
    if pts.shape != (n_points, 2):
        raise ValueError(f"Arquivo .tem inválido: {tem_path} (shape={pts.shape})")
    return pts


def add_boundary_points(pts: np.ndarray, width: int, height: int) -> np.ndarray:
    """Adiciona 8 pontos de borda da imagem para fechar a triangulação de Delaunay."""
    w_max, h_max = float(width - 1), float(height - 1)
    boundary = np.array(
        [
            [0.0, 0.0],
            [w_max / 2.0, 0.0],
            [w_max, 0.0],
            [w_max, h_max / 2.0],
            [w_max, h_max],
            [w_max / 2.0, h_max],
            [0.0, h_max],
            [0.0, h_max / 2.0],
        ],
        dtype=np.float32,
    )
    pts_clipped = np.column_stack(
        [np.clip(pts[:, 0], 0.0, w_max), np.clip(pts[:, 1], 0.0, h_max)]
    ).astype(np.float32)
    return np.vstack([pts_clipped, boundary])


def warp_and_blend_morph(
    img_a_bgr: np.ndarray,
    img_b_bgr: np.ndarray,
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    alpha: float = MORPH_ALPHA,
) -> np.ndarray:
    """Gera morph landmark-based via triangulação de Delaunay + warp afim OpenCV."""
    if img_a_bgr.shape != img_b_bgr.shape:
        img_b_bgr = cv2.resize(
            img_b_bgr,
            (img_a_bgr.shape[1], img_a_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    h, w = img_a_bgr.shape[:2]
    pa = add_boundary_points(pts_a, w, h)
    pb = add_boundary_points(pts_b, w, h)
    pm = (1.0 - alpha) * pa + alpha * pb

    delaunay = Delaunay(pm)
    img_a_f = img_a_bgr.astype(np.float32)
    img_b_f = img_b_bgr.astype(np.float32)

    accum_img = np.zeros((h, w, 3), dtype=np.float32)
    accum_weight = np.zeros((h, w, 1), dtype=np.float32)

    for tri_idx in delaunay.simplices:
        t_a = pa[tri_idx]
        t_b = pb[tri_idx]
        t_m = pm[tri_idx]

        r_a = cv2.boundingRect(t_a)
        r_b = cv2.boundingRect(t_b)
        r_m = cv2.boundingRect(t_m)

        if r_a[2] <= 0 or r_a[3] <= 0 or r_b[2] <= 0 or r_b[3] <= 0 or r_m[2] <= 0 or r_m[3] <= 0:
            continue

        # Coordenadas relativas às respectivas caixas delimitadoras
        ta_rel = np.array([[p[0] - r_a[0], p[1] - r_a[1]] for p in t_a], dtype=np.float32)
        tb_rel = np.array([[p[0] - r_b[0], p[1] - r_b[1]] for p in t_b], dtype=np.float32)
        tm_rel = np.array([[p[0] - r_m[0], p[1] - r_m[1]] for p in t_m], dtype=np.float32)

        patch_a = img_a_f[r_a[1] : r_a[1] + r_a[3], r_a[0] : r_a[0] + r_a[2]]
        patch_b = img_b_f[r_b[1] : r_b[1] + r_b[3], r_b[0] : r_b[0] + r_b[2]]

        mat_a = cv2.getAffineTransform(ta_rel, tm_rel)
        mat_b = cv2.getAffineTransform(tb_rel, tm_rel)

        warp_a = cv2.warpAffine(
            patch_a,
            mat_a,
            (r_m[2], r_m[3]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        warp_b = cv2.warpAffine(
            patch_b,
            mat_b,
            (r_m[2], r_m[3]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

        blended = (1.0 - alpha) * warp_a + alpha * warp_b

        mask = np.zeros((r_m[3], r_m[2]), dtype=np.float32)
        cv2.fillConvexPoly(mask, np.round(tm_rel).astype(np.int32), 1.0, lineType=cv2.LINE_AA)
        mask_3 = mask[:, :, None]

        y0, y1 = r_m[1], r_m[1] + r_m[3]
        x0, x1 = r_m[0], r_m[0] + r_m[2]
        accum_img[y0:y1, x0:x1] += blended * mask_3
        accum_weight[y0:y1, x0:x1] += mask_3

    # Preenche qualquer pixel não coberto (se houver) com blend direto
    fallback = (1.0 - alpha) * img_a_f + alpha * img_b_f
    valid = accum_weight > 1e-6
    out = np.where(valid, accum_img / np.maximum(accum_weight, 1e-6), fallback)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def detect_and_crop_face(
    img_rgb: np.ndarray,
    mtcnn: MTCNN,
    output_size: int = IMAGE_SIZE,
    scale_factor: float = 1.28,
) -> np.ndarray:
    """Recorta a face em caixa quadrada padronizada preservando proporção 1:1."""
    pil_img = Image.fromarray(img_rgb)
    boxes, probs = mtcnn.detect(pil_img)

    h, w = img_rgb.shape[:2]
    if boxes is not None and len(boxes) > 0:
        best_idx = int(np.argmax(probs))
        x1, y1, x2, y2 = boxes[best_idx]
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        side = max(x2 - x1, y2 - y1) * scale_factor
    else:
        # Fallback seguro caso o detector não retorne caixa
        cx, cy = w * 0.5, h * 0.48
        side = min(w, h) * 0.65

    half = side * 0.5
    left = int(round(cx - half))
    top = int(round(cy - half))
    right = int(round(cx + half))
    bottom = int(round(cy + half))

    # Padding por replicação de borda caso a caixa extrapole a imagem
    pad_l = max(0, -left)
    pad_t = max(0, -top)
    pad_r = max(0, right - w)
    pad_b = max(0, bottom - h)

    if any(p > 0 for p in (pad_l, pad_t, pad_r, pad_b)):
        img_padded = cv2.copyMakeBorder(
            img_rgb, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_REPLICATE
        )
        left += pad_l
        right += pad_l
        top += pad_t
        bottom += pad_t
    else:
        img_padded = img_rgb

    crop = img_padded[top:bottom, left:right]
    interp = cv2.INTER_AREA if crop.shape[0] >= output_size else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (output_size, output_size), interpolation=interp)
    return resized


@torch.no_grad()
def compute_facenet_embeddings(
    aligned_paths: Dict[str, Path],
    resnet: InceptionResnetV1,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Extrai embeddings L2-normalizados (512-d) das faces recortadas."""
    embeddings: Dict[str, np.ndarray] = {}
    for subj_id, path in tqdm(aligned_paths.items(), desc="Embeddings FaceNet (pareamento)"):
        img = Image.open(path).convert("RGB").resize((160, 160), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        # Padronização fixa esperada pelo facenet-pytorch: (x - 127.5) / 128.0
        tensor = torch.from_numpy((arr - 127.5) / 128.0).permute(2, 0, 1).unsqueeze(0).to(device)
        emb = resnet(tensor).cpu().numpy()[0]
        norm = np.linalg.norm(emb)
        embeddings[subj_id] = emb / max(norm, 1e-12)
    return embeddings


def create_subject_splits(subjects_df: pd.DataFrame) -> Dict[str, str]:
    """Cria split estritamente subject-disjoint (60/20/20) estratificado por gênero."""
    train_ratio = SPLIT_RATIOS["train"]
    val_ratio = SPLIT_RATIOS["val"]
    test_ratio = SPLIT_RATIOS["test"]
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0)

    train_df, temp_df = train_test_split(
        subjects_df,
        test_size=(1.0 - train_ratio),
        stratify=subjects_df["gender"],
        random_state=SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=temp_df["gender"],
        random_state=SEED,
    )

    split_map: Dict[str, str] = {}
    for s in train_df["subject_id"]:
        split_map[s] = "train"
    for s in val_df["subject_id"]:
        split_map[s] = "val"
    for s in test_df["subject_id"]:
        split_map[s] = "test"
    return split_map


def select_similar_pairs_within_split(
    subjects_df: pd.DataFrame,
    embeddings: Dict[str, np.ndarray],
    top_k: int = TOP_K_SIMILAR,
) -> List[Tuple[str, str, str, float]]:
    """Seleciona pares únicos (A < B) do mesmo gênero mais similares dentro de cada split.

    Retorna lista de `(subject_a, subject_b, split, cosine_similarity)`.
    """
    selected_pairs: List[Tuple[str, str, str, float]] = []

    for split_name, split_group in subjects_df.groupby("split"):
        for _gender, gender_group in split_group.groupby("gender"):
            subjs = sorted(gender_group["subject_id"].tolist())
            if len(subjs) < 2:
                continue

            pair_scores: Dict[Tuple[str, str], float] = {}
            for s_a in subjs:
                sims = []
                emb_a = embeddings[s_a]
                for s_b in subjs:
                    if s_a == s_b:
                        continue
                    sim = float(np.dot(emb_a, embeddings[s_b]))
                    sims.append((sim, s_b))
                sims.sort(key=lambda x: x[0], reverse=True)
                for sim, s_b in sims[: min(top_k, len(sims))]:
                    pair = (s_a, s_b) if s_a < s_b else (s_b, s_a)
                    pair_scores[pair] = sim

            for (s_a, s_b), sim in sorted(pair_scores.items()):
                selected_pairs.append((s_a, s_b, str(split_name), sim))

    return selected_pairs


def discover_external_frll_morphs(
    split_map: Dict[str, str],
    gender_map: Dict[str, str],
    mtcnn: MTCNN,
) -> List[dict]:
    """Indexa opcionalmente morphs do FRLL-Morphs (Idiap) colocados em `data/raw/frll_morphs/`."""
    records: List[dict] = []
    if not FRLL_MORPHS_DIR.exists():
        return records

    pattern = re.compile(r"(\d{3})_03[_-](\d{3})_03")
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}

    for subdir in sorted(FRLL_MORPHS_DIR.iterdir()):
        if not subdir.is_dir():
            continue
        generator_name = f"frll_morphs_{subdir.name}"
        out_dir = ALIGNED_DIR / "morphs_external" / subdir.name
        out_dir.mkdir(parents=True, exist_ok=True)

        img_files = [p for p in sorted(subdir.rglob("*")) if p.suffix.lower() in image_exts]
        if not img_files:
            continue

        print(f"[External] Processando {len(img_files)} morphs de {generator_name}...")
        for img_path in tqdm(img_files, desc=f"Recorte {generator_name}"):
            match = pattern.search(img_path.name)
            if not match:
                continue
            s_a, s_b = match.group(1), match.group(2)
            if s_a not in split_map or s_b not in split_map:
                continue
            # Regra subject-disjoint estrita: descarta morphs cujos pais cruzam splits
            if split_map[s_a] != split_map[s_b]:
                continue

            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            crop_rgb = detect_and_crop_face(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), mtcnn)
            out_path = out_dir / f"{s_a}_{s_b}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))

            records.append(
                {
                    "sample_id": f"{generator_name}_{s_a}_{s_b}",
                    "aligned_path": str(out_path.relative_to(METADATA_CSV.parent.parent)).replace("\\", "/"),
                    "raw_path": str(img_path.relative_to(METADATA_CSV.parent.parent)).replace("\\", "/"),
                    "label": LABEL_MORPH,
                    "class_name": "morph",
                    "expression": "neutral",
                    "subject_a": s_a,
                    "subject_b": s_b,
                    "gender": gender_map.get(s_a, "unknown"),
                    "split": split_map[s_a],
                    "generator": generator_name,
                    "pair_similarity": np.nan,
                }
            )
    return records


def save_sample_morphs_grid(
    metadata_df: pd.DataFrame,
    output_path: Path,
    n_samples: int = 4,
) -> None:
    """Gera grade visual (Sujeito A | Morph(A,B) | Sujeito B) para inspeção e artigo."""
    root = METADATA_CSV.parent.parent
    morphs = metadata_df[
        (metadata_df["label"] == LABEL_MORPH) & (metadata_df["generator"] == "opencv_delaunay")
    ].copy()
    if morphs.empty:
        return

    # Seleciona pares de maior similaridade (balanceando masculino e feminino)
    chosen_rows = []
    for g in ("female", "male"):
        sub = morphs[morphs["gender"] == g].sort_values("pair_similarity", ascending=False)
        chosen_rows.append(sub.head(n_samples // 2))
    chosen = pd.concat(chosen_rows).head(n_samples)

    bona_neutral = metadata_df[
        (metadata_df["label"] == LABEL_BONA_FIDE) & (metadata_df["expression"] == "neutral")
    ].set_index("subject_a")["aligned_path"].to_dict()

    fig, axes = plt.subplots(len(chosen), 3, figsize=(8.2, 2.7 * len(chosen)))
    if len(chosen) == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = ["Bona Fide — Sujeito A", "Morph (α = 0,5)", "Bona Fide — Sujeito B"]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=11, fontweight="bold", pad=8)

    for row_idx, (_, row) in enumerate(chosen.iterrows()):
        s_a, s_b = str(row["subject_a"]), str(row["subject_b"])
        img_a = Image.open(root / bona_neutral[s_a]).convert("RGB")
        img_m = Image.open(root / row["aligned_path"]).convert("RGB")
        img_b = Image.open(root / bona_neutral[s_b]).convert("RGB")

        imgs = [img_a, img_m, img_b]
        captions = [
            f"ID {s_a} ({row['gender']})",
            f"Morph {s_a}+{s_b} (sim={row['pair_similarity']:.2f})",
            f"ID {s_b} ({row['gender']})",
        ]
        for col_idx in range(3):
            ax = axes[row_idx, col_idx]
            ax.imshow(imgs[col_idx])
            ax.set_xlabel(captions[col_idx], fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Exemplos de Face Morphing Landmark-Based (FRLL, Delaunay + OpenCV, 224×224)",
        fontsize=12,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def validate_metadata(df: pd.DataFrame) -> None:
    """Valida integridade do manifesto e garante protocolo estritamente subject-disjoint."""
    root = METADATA_CSV.parent.parent

    # 1. Verifica interseção ZERO de sujeitos entre train, val e test
    split_subjects: Dict[str, set] = {}
    for split_name, grp in df.groupby("split"):
        subjs = set(grp["subject_a"].dropna().astype(str))
        subjs |= set(grp["subject_b"].dropna().astype(str))
        subjs.discard("")
        split_subjects[str(split_name)] = subjs

    for s1 in ("train", "val", "test"):
        assert s1 in split_subjects and len(split_subjects[s1]) > 0, f"Split vazio: {s1}"
    assert len(split_subjects["train"] & split_subjects["val"]) == 0, "Vazamento train <-> val!"
    assert len(split_subjects["train"] & split_subjects["test"]) == 0, "Vazamento train <-> test!"
    assert len(split_subjects["val"] & split_subjects["test"]) == 0, "Vazamento val <-> test!"

    # 2. Verifica existência e dimensões de todas as imagens alinhadas
    for rel_path in df["aligned_path"]:
        full_path = root / rel_path
        assert full_path.exists(), f"Imagem ausente: {full_path}"
        with Image.open(full_path) as im:
            assert im.size == (IMAGE_SIZE, IMAGE_SIZE), f"Tamanho inválido em {full_path}: {im.size}"

    # 3. Verifica ausência de morphs duplicados por gerador
    morphs = df[df["label"] == LABEL_MORPH]
    dups = morphs.duplicated(subset=["generator", "subject_a", "subject_b"]).sum()
    assert dups == 0, f"Encontrados {dups} morphs duplicados!"

    print("[Validação OK] Protocolo 100% subject-disjoint confirmado!")
    for s in ("train", "val", "test"):
        sub_df = df[df["split"] == s]
        n_bf = int((sub_df["label"] == LABEL_BONA_FIDE).sum())
        n_m = int((sub_df["label"] == LABEL_MORPH).sum())
        print(
            f"  - {s:5s}: {len(split_subjects[s]):2d} sujeitos | "
            f"{n_bf:3d} bona fide | {n_m:3d} morphs | total={len(sub_df):3d}"
        )


def main(top_k: int = TOP_K_SIMILAR, include_external_morphs: bool = True) -> None:
    seed_everything(SEED)
    ensure_dirs()

    info_csv, neutral_dir, smiling_dir = download_and_extract_frll()

    # Carrega metadados demográficos do FRLL
    info_df = pd.read_csv(info_csv)
    info_df["subject_id"] = info_df["face_id"].astype(int).map(lambda x: f"{x:03d}")
    info_df = info_df.rename(columns={"face_gender": "gender", "face_age": "age", "face_eth": "ethnicity"})

    # Verifica correspondência exata de arquivos
    valid_rows = []
    for _, row in info_df.iterrows():
        sid = row["subject_id"]
        n_jpg = neutral_dir / f"{sid}_03.jpg"
        n_tem = neutral_dir / f"{sid}_03.tem"
        s_jpg = smiling_dir / f"{sid}_08.jpg"
        if n_jpg.exists() and n_tem.exists() and s_jpg.exists():
            valid_rows.append(
                {
                    "subject_id": sid,
                    "gender": str(row["gender"]).strip().lower(),
                    "age": row["age"],
                    "ethnicity": str(row["ethnicity"]).strip(),
                    "neutral_jpg": n_jpg,
                    "neutral_tem": n_tem,
                    "smiling_jpg": s_jpg,
                }
            )
    subjects_df = pd.DataFrame(valid_rows).sort_values("subject_id").reset_index(drop=True)
    assert len(subjects_df) == 102, f"Esperados 102 sujeitos no FRLL, encontrados {len(subjects_df)}"

    # Split subject-disjoint ANTES do pareamento
    split_map = create_subject_splits(subjects_df)
    subjects_df["split"] = subjects_df["subject_id"].map(split_map)
    gender_map = dict(zip(subjects_df["subject_id"], subjects_df["gender"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] Dispositivo: {device} | Sujeitos FRLL: {len(subjects_df)}")

    mtcnn = MTCNN(keep_all=False, device=device)
    resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    # 1. Recorte facial padronizado (224x224 PNG) de todas as imagens bona fide
    bf_dir = ALIGNED_DIR / "bona_fide"
    bf_dir.mkdir(parents=True, exist_ok=True)
    root = METADATA_CSV.parent.parent

    records: List[dict] = []
    neutral_aligned_paths: Dict[str, Path] = {}

    for _, row in tqdm(subjects_df.iterrows(), total=len(subjects_df), desc="Recorte bona fide"):
        sid = row["subject_id"]
        for expr, raw_col in (("neutral", "neutral_jpg"), ("smiling", "smiling_jpg")):
            raw_path: Path = row[raw_col]
            out_path = bf_dir / f"{sid}_{expr}.png"
            if not out_path.exists():
                img_bgr = cv2.imread(str(raw_path))
                crop_rgb = detect_and_crop_face(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), mtcnn)
                cv2.imwrite(str(out_path), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))

            if expr == "neutral":
                neutral_aligned_paths[sid] = out_path

            records.append(
                {
                    "sample_id": f"bf_{sid}_{expr}",
                    "aligned_path": str(out_path.relative_to(root)).replace("\\", "/"),
                    "raw_path": str(raw_path.relative_to(root)).replace("\\", "/"),
                    "label": LABEL_BONA_FIDE,
                    "class_name": "bona_fide",
                    "expression": expr,
                    "subject_a": sid,
                    "subject_b": "",
                    "gender": row["gender"],
                    "split": row["split"],
                    "generator": "bona_fide",
                    "pair_similarity": np.nan,
                }
            )

    # 2. Embeddings das faces neutras para pareamento por maior similaridade (mesmo gênero)
    embeddings = compute_facenet_embeddings(neutral_aligned_paths, resnet, device)
    pairs = select_similar_pairs_within_split(subjects_df, embeddings, top_k=top_k)
    print(f"[Pareamento] Selecionados {len(pairs)} pares únicos (same-gender, top-{top_k}, intra-split).")

    # 3. Geração de morphs (Delaunay + OpenCV, alpha=0.5) e recorte facial padronizado
    morph_raw_out_dir = MORPHS_RAW_DIR / "opencv_delaunay"
    morph_aligned_out_dir = ALIGNED_DIR / "morphs_opencv_delaunay"
    morph_raw_out_dir.mkdir(parents=True, exist_ok=True)
    morph_aligned_out_dir.mkdir(parents=True, exist_ok=True)

    subj_lookup = subjects_df.set_index("subject_id")
    for s_a, s_b, split_name, sim in tqdm(pairs, desc="Gerando e recortando morphs"):
        raw_morph_path = morph_raw_out_dir / f"{s_a}_{s_b}.png"
        aligned_morph_path = morph_aligned_out_dir / f"{s_a}_{s_b}.png"

        if not raw_morph_path.exists():
            img_a = cv2.imread(str(subj_lookup.loc[s_a, "neutral_jpg"]))
            img_b = cv2.imread(str(subj_lookup.loc[s_b, "neutral_jpg"]))
            pts_a = parse_tem_landmarks(subj_lookup.loc[s_a, "neutral_tem"])
            pts_b = parse_tem_landmarks(subj_lookup.loc[s_b, "neutral_tem"])
            morph_bgr = warp_and_blend_morph(img_a, img_b, pts_a, pts_b, alpha=MORPH_ALPHA)
            cv2.imwrite(str(raw_morph_path), morph_bgr)
        else:
            morph_bgr = cv2.imread(str(raw_morph_path))

        if not aligned_morph_path.exists():
            crop_rgb = detect_and_crop_face(cv2.cvtColor(morph_bgr, cv2.COLOR_BGR2RGB), mtcnn)
            cv2.imwrite(str(aligned_morph_path), cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))

        records.append(
            {
                "sample_id": f"morph_cv_{s_a}_{s_b}",
                "aligned_path": str(aligned_morph_path.relative_to(root)).replace("\\", "/"),
                "raw_path": str(raw_morph_path.relative_to(root)).replace("\\", "/"),
                "label": LABEL_MORPH,
                "class_name": "morph",
                "expression": "neutral",
                "subject_a": s_a,
                "subject_b": s_b,
                "gender": gender_map[s_a],
                "split": split_name,
                "generator": "opencv_delaunay",
                "pair_similarity": round(sim, 6),
            }
        )

    # 4. Ingestão opcional de morphs externos (FRLL-Morphs Idiap)
    if include_external_morphs:
        ext_records = discover_external_frll_morphs(split_map, gender_map, mtcnn)
        if ext_records:
            print(f"[External] Adicionados {len(ext_records)} morphs externos subject-disjoint.")
            records.extend(ext_records)

    metadata_df = pd.DataFrame(records)
    validate_metadata(metadata_df)

    metadata_df.to_csv(METADATA_CSV, index=False)
    print(f"[Salvo] Manifesto salvo em: {METADATA_CSV}")

    sample_grid_path = FIGURES_DIR / "sample_morphs.png"
    save_sample_morphs_grid(metadata_df, sample_grid_path, n_samples=4)
    print(f"[Salvo] Grade visual de morphs salva em: {sample_grid_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 1: Preparação de dados FRLL e geração de morphs.")
    parser.add_argument("--top-k", type=int, default=TOP_K_SIMILAR, help="Top-k pares mais similares por sujeito.")
    parser.add_argument(
        "--no-external",
        action="store_true",
        help="Ignora eventuais morphs externos em data/raw/frll_morphs/.",
    )
    args = parser.parse_args()
    main(top_k=args.top_k, include_external_morphs=not args.no_external)
