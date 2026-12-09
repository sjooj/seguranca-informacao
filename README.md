# Avaliação de Vulnerabilidade Biométrica e Robustez de Detectores S-MAD contra Face Morphing sob Compressão JPEG

Repositório experimental da disciplina de **Segurança da Informação (Análise Forense Digital / Biometria)** focado em:

1. **Avaliação de Vulnerabilidade Biométrica (RQ1):** Suscetibilidade de sistemas modernos de reconhecimento facial (*FaceNet / InceptionResnetV1* pré-treinado em `VGGFace2` e `CASIA-WebFace`) a ataques de *face morphing*, medida via **MMPMR** (Scherhag et al., 2017) em limiares $\text{FMR} = 1\%$ e $0{,}1\%$.
2. **Comparação Sistemática de Detectores S-MAD (RQ2):** Avaliação em protocolo estritamente ***subject-disjoint*** de três paradigmas clássicos:
   - **2A (Textura Espacial):** Multi-scale Uniform LBP ($R \in \{1,2,3\}$, grade $4\times 4$) + SVM Linear (`Raghavendra et al., 2016`).
   - **2B (Domínio da Frequência):** Perfil Azimutal 1D da 2D-FFT (janela de Hann) + SVM RBF / Random Forest.
   - **2C (Deep Learning):** ResNet18 pré-treinada (*transfer learning* com `BCEWithLogitsLoss`).
3. **Robustez a Degradação Realista e Mitigação (RQ3 & RQ4):** Impacto da compressão JPEG ($Q \in \{90, 75, 50\}$ vs. PNG limpo) em todos os detectores e ganho obtido pela extensão **2C+ (ResNet18 com *JPEG data augmentation* estocástica $Q \in [40, 95]$)**.

Todas as métricas de detecção seguem as normas **ISO/IEC 30107-3** e **ISO/IEC 20059** (APCER/MACER, BPCER, EER, $\text{BPCER}_{10}$, $\text{BPCER}_{20}$, ROC-AUC e curvas DET).

---

## Datasets Utilizados

- **Base *Bona Fide* (download automático via script):**
  - **FRLL — Face Research Lab London Set** (DeBruine & Jones, 2017), licença **CC BY 4.0**.
  - DOI oficial (Figshare v5): https://doi.org/10.6084/m9.figshare.5047666.v5
  - Contém 102 sujeitos (53 masculino, 49 feminino), fotos frontais `neutral_front` (`*_03.jpg`) e `smiling_front` (`*_08.jpg`), metadados demográficos (`london_faces_info.csv`) e **189 landmarks oficiais** (`.tem`).
- **Base de *Morphs*:**
  - **Gerador Reprodutível Integrado (`opencv_delaunay`):** Pareamento *same-gender top-5* mais similares via FaceNet dentro de cada split *subject-disjoint*, seguido de triangulação de Delaunay + *warp* afim OpenCV ($\alpha = 0{,}5$) sobre os 189 landmarks oficiais (328 morphs, 532 faces alinhadas `224×224` PNG sem perdas).
  - **Suporte Opcional a *Cross-Generator*:** **FRLL-Morphs** (Idiap Research Institute): https://www.idiap.ch/en/dataset/frll-morphs. Caso possua acesso acadêmico, basta extrair as subpastas de morphs em `data/raw/frll_morphs/` e reexecutar `src/01_prepare_data.py`.

---

## Estrutura do Repositório

```text
seguranca-informacao/
├── PLAN.md                      # Plano metodológico e breakdown das tasks
├── CONTEXT.md                   # Estado vivo do projeto
├── DEV_LOG.md                   # Diário cronológico de desenvolvimento
├── README.md                    # Este guia reprodutível
├── requirements.txt             # Dependências pinadas
├── src/
│   ├── config.py                # Caminhos, seed (42) e hiperparâmetros globais
│   ├── image_utils.py           # Leitura padronizada e compressão JPEG em memória
│   ├── metrics.py               # EER, APCER, BPCER10/20, AUC, FMR, FNMR, MMPMR e DET
│   ├── 01_prepare_data.py       # Download FRLL, morphs Delaunay+OpenCV, crop MTCNN e split
│   ├── 02_eval_vulnerability.py # Exp. 1: Vulnerabilidade biométrica (FaceNet + MMPMR)
│   ├── 03_smad_lbp.py           # Exp. 2A: Multi-scale Uniform LBP + SVM
│   ├── 04_smad_fft.py           # Exp. 2B: Perfil Azimutal 2D-FFT + SVM/RF
│   ├── 05_smad_cnn.py           # Exp. 2C & 2C+: ResNet18 Limpo vs. JPEG-Aug (GPU-ready)
│   └── 06_eval_robustness.py    # Exp. 3: Robustez JPEG (Q=90,75,50), tabelas e curvas DET
├── tests/
│   ├── test_metrics.py          # Testes unitários das métricas ISO/IEC e MMPMR
│   └── test_pipeline_smoke.py   # Testes smoke (split subject-disjoint, CNN e checkpoint)
├── results/
│   ├── tables/                  # CSVs, Markdown e LaTeX consolidados
│   └── figures/                 # Gráficos 300 DPI prontos para o artigo
└── report/
    ├── artigo.md                # Artigo científico completo (Markdown)
    ├── artigo.tex               # Artigo científico em LaTeX (formato acadêmico)
    └── references.bib           # Referências bibliográficas em BibTeX
```

---

## Instalação e Configuração

### 1. Ambiente virtual e dependências

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install --no-deps facenet-pytorch==2.6.0
```

> **Nota sobre GPU (CUDA):** Na máquina com GPU NVIDIA, instale o `torch` e `torchvision` com suporte a CUDA a partir de https://pytorch.org/get-started/locally/ antes (ou em substituição) das rodas CPU do `requirements.txt`, e instale `facenet-pytorch==2.6.0` com `--no-deps` (a wheel declara *pins* legados `numpy<2` / `torch<2.3`, mas é puro Python e totalmente compatível com PyTorch 2.x / NumPy 2.x).

### 2. Verificar testes unitários

```bash
python -m pytest -v
```

---

## Execução Reprodutível Ponta a Ponta

Todos os scripts usam `SEED = 42` fixa e protocolo 100% *subject-disjoint* (`61` sujeitos treino / `20` validação / `21` teste; zero interseção entre partições).

```bash
# Task 1: Download automático do FRLL, geração dos 328 morphs, recorte 224x224 e split
python -m src.01_prepare_data

# Task 2 (Experimento 1): Vulnerabilidade biométrica (FaceNet VGGFace2 & CASIA-WebFace)
python -m src.02_eval_vulnerability

# Task 3 (Experimento 2A): S-MAD Textura (Multi-scale Uniform LBP + SVM)
python -m src.03_smad_lbp

# Task 4 (Experimento 2B): S-MAD Frequência (Perfil Azimutal 2D-FFT + SVM/RF)
python -m src.04_smad_fft

# Task 5 (Experimentos 2C & 2C+ — Recomendado executar na máquina com GPU):
python -m src.05_smad_cnn --device cuda --amp --num-workers 4
# (Em CPU, omita --device cuda --amp ou use --device auto)

# Task 6 (Experimento 3 — Avaliação consolidada dos 4 modelos sob JPEG Q=90, 75, 50):
python -m src.06_eval_robustness --require-all
```

> **Execução parcial sem GPU:** Caso execute `python -m src.06_eval_robustness` (sem `--require-all`) antes do treino das ResNet18, o script avalia automaticamente os modelos já presentes em `results/models/` (LBP e 2D-FFT). Após treinar `05_smad_cnn.py` na GPU, rode `python -m src.06_eval_robustness --require-all` para regerar automaticamente as tabelas (`final_comparison.{csv,md,tex}`) e figuras (`det_clean.png`, `det_jpeg50.png`, `eer_vs_jpeg.png`) com os 4 modelos.

---

## Resumo dos Resultados Já Obtidos

### Experimento 1 — Vulnerabilidade Biométrica (102 sujeitos, 328 morphs, probe `smiling`)

| Modelo Biométrico | Verif. EER | FNMR | FMR Alvo | Limiar $\tau$ | **MMPMR** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| FaceNet (`vggface2`) | 0,06% | 0,00% | 1,0% | 0,5043 | **88,41%** |
| FaceNet (`vggface2`) | 0,06% | 0,00% | 0,1% | 0,6552 | **43,90%** |
| FaceNet (`casia-webface`) | 0,00% | 0,00% | 1,0% | 0,5523 | **91,77%** |
| FaceNet (`casia-webface`) | 0,00% | 0,00% | 0,1% | 0,6506 | **69,51%** |

### Experimentos 2 & 3 — Detectores S-MAD sob Compressão JPEG (Conjunto de Teste *Subject-Disjoint*)

| Modelo | Clean (PNG) EER | JPEG Q=90 EER | JPEG Q=75 EER | JPEG Q=50 EER | Clean AUC | Q=50 AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LBP + SVM (2A) | **0,00%** | 10,61% | 26,19% | 23,81% | 1,0000 | 0,8503 |
| 2D-FFT (2B) | 2,38% | **4,55%** | **14,29%** | 40,48% | 0,9989 | 0,6753 |
| ResNet18 Limpo (2C) | *(GPU)* | *(GPU)* | *(GPU)* | *(GPU)* | *(GPU)* | *(GPU)* |
| ResNet18 JPEG-Aug (2C+) | *(GPU)* | *(GPU)* | *(GPU)* | *(GPU)* | *(GPU)* | *(GPU)* |

---

## Principais Figuras Geradas (`results/figures/`, 300 DPI)

- `sample_morphs.png` — Grade visual de *morphs* gerados (Sujeito A | Morph $\alpha=0{,}5$ | Sujeito B).
- `score_distributions.png` — Distribuições de similaridade biométrica (Impostores, Genuínos e *Morphs*) com limiares FMR.
- `fft_radial_profile.png` — Perfil azimutal médio da 2D-FFT e atenuação espectral $\Delta$ em altas frequências.
- `cnn_training_curves.png` — Curvas de *loss* e EER na validação (gerada após `05_smad_cnn.py`).
- `det_clean.png`, `det_jpeg50.png` e `eer_vs_jpeg.png` — Curvas DET e degradação frente à compressão JPEG.
