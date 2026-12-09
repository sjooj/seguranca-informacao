# Avaliação de Vulnerabilidade Biométrica e Robustez de Detectores S-MAD contra Ataques de Face Morphing sob Compressão JPEG

**Disciplina:** Segurança da Informação (Análise Forense Digital / Biometria)  
**Repositório:** `seguranca-informacao` (seed global = 42, protocolo *subject-disjoint*)

---

## Resumo

Ataques de *face morphing* comprometem a integridade de sistemas de verificação biométrica e documentos eletrônicos de viagem (*eMRTDs*) ao fundir características faciais de dois indivíduos distintos em uma única fotografia de cadastro, permitindo que ambos sejam autenticados com o mesmo documento. Este trabalho conduz uma investigação empírica em duas frentes sobre o *Face Research Lab London Set* (FRLL, 102 sujeitos): (i) quantificação da vulnerabilidade de reconhecedores faciais profundos (*FaceNet / InceptionResnetV1* pré-treinado em `VGGFace2` e `CASIA-WebFace`) por meio da métrica **MMPMR** em limiares operacionais rigorosos ($\text{FMR} = 1\%$ e $0{,}1\%$); e (ii) avaliação comparativa, sob um protocolo estritamente *subject-disjoint*, de detectores *Single-Image Morphing Attack Detection* (S-MAD) pertencentes a três paradigmas — textura espacial (Multi-scale Uniform LBP + SVM), domínio da frequência (Perfil Azimutal da 2D-FFT + SVM) e aprendizado profundo (ResNet18) — acrescidos de uma modificação de treinamento baseada em compressão JPEG estocástica ($Q \in [40, 95]$). Os resultados de vulnerabilidade revelam taxas de sucesso de ataque alarmantes: embora ambos os reconhecedores apresentem verificação nominal quase perfeita ($\text{EER} \le 0{,}06\%$, $\text{FNMR} = 0{,}00\%$), a MMPMR atinge **88,41%** (`VGGFace2`) e **91,77%** (`CASIA-WebFace`) em $\text{FMR} = 1\%$, mantendo-se em **43,90%** e **69,51%** mesmo em $\text{FMR} = 0{,}1\%$. Nos experimentos S-MAD em imagens limpas (PNG), os detectores clássicos atingem separação quase perfeita ($\text{EER} = 0{,}00\%$ para LBP+SVM; $\text{EER} = 2{,}38\%$ para 2D-FFT), porém sofrem severa degradação sob compressão JPEG realista: em $Q = 50$, a EER do LBP sobe para **23,81%** ($\text{BPCER}_{20} = 56{,}43\%$) e a da 2D-FFT colapsa para **40,48%** ($\text{AUC} = 0{,}6753$). `[PREENCHER APÓS EXECUÇÃO GPU: resumo numérico do desempenho da ResNet18 Limpa (2C) vs. ResNet18 JPEG-Aug (2C+) em Clean e Q=50]`.

**Palavras-chave:** *Face Morphing*, Vulnerabilidade Biométrica, MMPMR, S-MAD, Análise Forense Digital, Compressão JPEG, ISO/IEC 30107-3, ISO/IEC 20059.

---

## Abstract

Face morphing attacks undermine the security of biometric verification systems and electronic Machine Readable Travel Documents (eMRTDs) by blending facial traits of two distinct individuals into a single enrollment image, enabling both contributors to verify against the same identity document. This study presents a two-part empirical evaluation on the Face Research Lab London Set (FRLL, 102 subjects): (i) biometric vulnerability analysis of deep face recognition systems (FaceNet / InceptionResnetV1 pretrained on VGGFace2 and CASIA-WebFace) quantified via MMPMR at operational thresholds of FMR = 1% and 0.1%; and (ii) a strictly subject-disjoint benchmark of Single-Image Morphing Attack Detection (S-MAD) methods across three paradigms—spatial micro-texture (Multi-scale Uniform LBP + SVM), frequency domain (2D-FFT azimuthal profile + SVM), and deep learning (ResNet18)—alongside a training-time mitigation using stochastic JPEG compression augmentation ($Q \in [40, 95]$). Despite near-perfect nominal verification ($\text{EER} \le 0.06\%$, $\text{FNMR} = 0.00\%$), FaceNet exhibits severe vulnerability, reaching **88.41%** (VGGFace2) and **91.77%** (CASIA-WebFace) MMPMR at FMR = 1%, and **43.90%** / **69.51%** at FMR = 0.1%. While handcrafted S-MAD detectors achieve near-zero EER on lossless PNG images (0.00% for LBP+SVM; 2.38% for 2D-FFT), realistic JPEG compression severely degrades both paradigms, driving EER up to **23.81%** (LBP) and **40.48%** (2D-FFT) at $Q=50$. `[FILL AFTER GPU RUN: quantitative summary of ResNet18-Clean vs. ResNet18-JPEG-Aug]`.

---

## 1. Introdução

A adoção massiva de sistemas automatizados de reconhecimento facial em controles fronteiriços (*Automatic Border Control — eGates*), validação remota de identidade (*Know Your Customer — KYC*) e emissão de documentos oficiais trouxe ganhos expressivos de eficiência, mas introduziu novas superfícies de ataque. Entre elas, o ataque de ***face morphing*** destaca-se por sua gravidade institucional: demonstrado inicialmente por Ferrara, Franco e Maltoni (2014) sob o conceito de *"The Magic Passport"*, o ataque consiste em combinar geometricamente e fotometricamente duas faces reais — um indivíduo sem restrições legais (cúmplice) e um indivíduo procurado ou impedido — em uma única fotografia de aparência natural.

Se o *morph* for aceito no momento da emissão do documento eletrônico (*eMRTD*, padronizado pelo ICAO Doc 9303), o passaporte legítimo passa a carregar um vetor biométrico intermediário capaz de autenticar **ambos** os indivíduos em sistemas automáticos e, frequentemente, enganar inspetores humanos. Embora países como o Brasil mitiguem parte desse risco por meio da captura fotográfica ao vivo em postos oficiais na emissão de passaportes, diversos países ainda permitem o envio de fotografias impressas ou digitais pelo requerente (inclusive em processos de visto, renovação online e onboarding bancário/KYC), mantendo o *face morphing* como uma ameaça prática relevante.

Na literatura forense, o problema de detectar imagens *morphed* é dividido em *Differential MAD* (D-MAD, que compara a imagem suspeita a uma captura ao vivo confiável) e ***Single-Image MAD* (S-MAD)**, que analisa exclusivamente a foto submetida no ato de emissão do documento. Embora detectores S-MAD alcancem taxas de erro muito baixas em bancos laboratoriais sem compressão (PNG), sua transferência para cenários reais enfrenta um obstáculo crítico: **portais de documentos e especificações do ICAO Doc 9303 impõem limites rígidos de tamanho de arquivo**, sujeitando as fotos a compressão JPEG com perdas. A quantização DCT do JPEG atua como um filtro passa-baixas que suprime exatamente os vestígios de micro-textura e atenuação espectral utilizados por detectores forenses clássicos (Neubert et al., 2018; Venkatesh et al., 2021).

Diante desse cenário, este trabalho responde a quatro Perguntas de Pesquisa (RQs):
- **RQ1 (Vulnerabilidade Biométrica):** Qual a suscetibilidade de sistemas modernos de reconhecimento facial (*FaceNet* treinado em `VGGFace2` e `CASIA-WebFace`) frente a ataques de *face morphing*, medida via **MMPMR** em $\text{FMR} = 1\%$ e $0{,}1\%$?
- **RQ2 (Comparação S-MAD em Condição Limpa):** Sob um protocolo estritamente *subject-disjoint*, qual o desempenho comparativo (EER, $\text{BPCER}_{10}$, $\text{BPCER}_{20}$, ROC-AUC) entre textura espacial (LBP+SVM), domínio da frequência (2D-FFT+SVM) e aprendizado profundo (ResNet18)?
- **RQ3 (Robustez à Compressão JPEG):** Como a compressão JPEG ($Q \in \{90, 75, 50\}$) degrada o desempenho de cada paradigma S-MAD?
- **RQ4 (Mitigação via *JPEG Data Augmentation*):** Treinar a ResNet18 com compressão JPEG estocástica ($Q \in [40, 95]$) recupera a robustez em cenários comprimidos sem comprometer o desempenho em imagens limpas?

---

## 2. Revisão da Literatura e Normatização

### 2.1 Ataques de *Face Morphing* e Avaliação de Vulnerabilidade
Ferrara et al. (2014) formalizaram o pipeline clássico de *morphing* baseado em *landmarks* faciais: detecção de pontos fiduciais em duas faces $A$ e $B$, triangulação de Delaunay sobre a geometria média $(1-\alpha)P_A + \alpha P_B$, deformação afim (*affine warping*) por triângulo e mistura linear de intensidades (*alpha blending*, tipicamente $\alpha = 0{,}5$).

Para padronizar a avaliação do risco biométrico, Scherhag et al. (2017) introduziram a métrica **MMPMR** (*Mated Morph Presentation Match Rate*), definida como a fração de imagens *morphed* $M(A, B)$ que atingem simultaneamente o limiar operacional $\tau$ contra amostras *probe* de ambos os progenitores $A$ e $B$:

$$\text{MMPMR}(\tau) = \frac{1}{M} \sum_{m=1}^{M} \mathbb{I}\!\left[\min\!\left(s(M_m, P_{A_m}),\; s(M_m, P_{B_m})\right) \ge \tau\right]$$

onde $\tau$ é calibrado sobre comparações de impostores (*non-mated*) em pontos de operação padronizados (ex.: $\text{FMR} = 1\%$ ou $\text{FMR} = 0{,}1\%$, conforme recomendações da Frontex e ICAO Doc 9303). Posteriormente, Scherhag et al. (2019) e Sarkar et al. (2020) ressaltaram que o pareamento de sujeitos visualmente similares e do mesmo gênero produz ataques muito mais realistas e que a avaliação de detectores exige particionamento estritamente ***subject-disjoint*** para evitar que modelos memorizem identidades em vez de artefatos de manipulação.

### 2.2 Paradigmas de Detecção S-MAD e Degradação por Pós-Processamento
Venkatesh et al. (2021) organizam os detectores S-MAD em grandes famílias complementares:
1. **Descritores de Micro-Textura Espacial:** Pioneiramente explorados por Raghavendra, Raja e Busch (2016) com LBP (*Local Binary Patterns*) e BSIF combinados a SVMs. Exploram o borramento sutil de poros, ruído de sensor e bordas induzido pela interpolação de pixels.
2. **Análise no Domínio da Frequência:** Como o *warping* bilinear e a média entre duas imagens atuam como um filtro passa-baixas, imagens *morphed* exibem queda sistemática de energia espectral em médias e altas frequências na Transformada Rápida de Fourier 2D (2D-FFT).
3. **Redes Neurais Convolucionais (CNNs):** Arquiteturas pré-treinadas (ex.: ResNet18, He et al., 2016) ajustadas via *transfer learning* capturam simultaneamente artefatos de textura local e inconsistências estruturais (ex.: contorno ocular, assimetrias e *ghosting* residual).

Entretanto, Neubert et al. (2018) demonstraram no benchmark *StirTrace* que operações corriqueiras de pós-processamento — especialmente compressão JPEG e redimensionamento — degradam drasticamente detectores forenses treinados apenas em imagens sem compressão. Do ponto de vista normativo, o desempenho S-MAD deve ser reportado seguindo as normas **ISO/IEC 30107-3** e **ISO/IEC 20059**, por meio das taxas **APCER/MACER** (*Attack/Morphing Attack Presentation Classification Error Rate*), **BPCER** (*Bona Fide Presentation Classification Error Rate*), **EER** (*Equal Error Rate*), pontos operacionais **$\text{BPCER}_{10}$** (BPCER em $\text{APCER}=10\%$) e **$\text{BPCER}_{20}$** (BPCER em $\text{APCER}=5\%$), **ROC-AUC** e **curvas DET** (*Detection Error Trade-off*).

---

## 3. Metodologia

### 3.1 Conjunto de Dados, Geração de *Morphs* e Protocolo *Subject-Disjoint*
Utilizou-se o ***Face Research Lab London Set* (FRLL v5)** (DeBruine & Jones, 2017; licença CC BY 4.0), composto por **102 adultos** (53 do gênero masculino e 49 do feminino) capturados em ambiente controlado de estúdio (1350×1350 px), contendo para cada sujeito uma foto frontal neutra (`*_03.jpg`), uma foto frontal sorrindo (`*_08.jpg`), metadados demográficos e **189 *landmarks* faciais anotados manualmente** (`.tem`).

Para eliminar qualquer possibilidade de vazamento de identidade (*identity leakage*), o particionamento **60% treino / 20% validação / 20% teste** (estratificado por gênero, `seed = 42`) foi aplicado **ao nível dos sujeitos antes da seleção de pares de morphing**:
- **Treino (`train`):** 61 sujeitos → 122 *bona fide* + 201 *morphs* = **323 imagens**;
- **Validação (`val`):** 20 sujeitos → 40 *bona fide* + 61 *morphs* = **101 imagens**;
- **Teste (`test`):** 21 sujeitos → 42 *bona fide* + 66 *morphs* = **108 imagens**;
- **Total:** **532 imagens** (204 *bona fide* + 328 *morphs*), com interseção **estritamente nula** de sujeitos (`subject_a` e `subject_b`) entre quaisquer pares de partições (verificada via asserções automatizadas em `pytest`).

Dentro de cada partição, extraíram-se *embeddings* L2-normalizados das faces neutras usando `InceptionResnetV1(pretrained='vggface2')` para selecionar os `top-5` vizinhos mais similares do mesmo gênero por sujeito (removendo duplicatas simétricas $(A,B)/(B,A)$). Cada *morph* ($\alpha = 0{,}5$) foi gerado via triangulação de Delaunay (`scipy.spatial.Delaunay`) sobre os 189 *landmarks* oficiais acrescidos de 8 pontos de borda, seguida de *warp* afim OpenCV (`INTER_LINEAR`, `BORDER_REFLECT_101`) e acumulação ponderada anti-costura. Todas as 532 faces (*bona fide* e *morphs*) foram recortadas de forma idêntica via `MTCNN` em caixa quadrada centralizada (`scale_factor = 1.28`, preservando razão de aspecto 1:1), redimensionadas para `224×224` px e armazenadas em PNG sem perdas. A Figura 1 (`results/figures/sample_morphs.png`) ilustra exemplos representativos.

### 3.2 Experimento 1 — Protocolo de Vulnerabilidade Biométrica
Avaliaram-se dois sistemas de reconhecimento facial `InceptionResnetV1` (Schroff et al., 2015): `vggface2` (modelo principal) e `casia-webface` (modelo independente do processo de pareamento, avaliando transferência *cross-FR*). Seguindo Sarkar et al. (2020), utilizaram-se imagens `neutral` ou `morph(A, B)` como documento de cadastro (*enrolment*) e imagens `smiling` como captura ao vivo (*probe*), construindo:
1. **102 comparações genuínas (*mated*):** `neutral(A)` vs. `smiling(A)`;
2. **5.108 comparações de impostores (*non-mated*, mesmo gênero):** `neutral(A)` vs. `smiling(B)`, $A \neq B$;
3. **328 ataques de *morph*:** $\min(\text{sim}(M(A,B), \text{smiling}(A)),\; \text{sim}(M(A,B), \text{smiling}(B)))$.

A similaridade foi medida pelo produto escalar (cosseno) de *embeddings* unitários (512-d). Os limiares $\tau$ foram calibrados empiricamente sobre os impostores em $\text{FMR} = 1\%$ e $\text{FMR} = 0{,}1\%$.

### 3.3 Experimentos 2A, 2B, 2C e 2C+ — Detectores S-MAD
- **2A — Multi-scale Uniform LBP + SVM (`src/03_smad_lbp.py`):** Converte a face para escala de cinza e extrai histogramas normalizados de Uniform LBP em três escalas ($R \in \{1, 2, 3\}$, $P = 8R$) sobre grade espacial $4\times 4$ (vetor de 864 atributos). O `StandardScaler` é ajustado exclusivamente no treino; hiperparâmetros de `LinearSVC` e `SVC(rbf)` (`class_weight='balanced'`) são escolhidos pelo menor EER na validação.
- **2B — Perfil Azimutal da 2D-FFT + SVM/RF (`src/04_smad_fft.py`):** Remove o valor médio da imagem em escala de cinza, aplica janela de Hann 2D (suprimindo vazamento espectral nas bordas), calcula o log-espectro de potência $\log(1 + |F(u,v)|^2)$ centralizado e agrega a média radial em 112 anéis concêntricos de frequência. Compara `RBF-SVC`, `LinearSVC` e `RandomForestClassifier` na validação.
- **2C — ResNet18 Limpo (`src/05_smad_cnn.py`):** *Fine-tuning* da `ResNet18` pré-treinada na ImageNet com cabeça `Dropout(0.3) -> Linear(512, 1)`, função de perda `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)`, otimizador `AdamW` ($\text{lr}=10^{-4}$, $\text{wd}=10^{-4}$), `CosineAnnealingLR` (até 25 épocas), *early stopping* (paciência 7) monitorando EER na validação e apenas *horizontal flip* ($p=0{,}5$) no treino.
- **2C+ — ResNet18 com *JPEG Data Augmentation* (`src/05_smad_cnn.py`):** Arquitetura, seed e hiperparâmetros idênticos ao 2C, acrescentando compressão JPEG estocástica em memória ($Q \sim \mathcal{U}\{40, \dots, 95\}$ com probabilidade $p = 0{,}75$) durante o treinamento, forçando a rede a abandonar pistas frágeis de alta frequência em favor de indícios estruturais resilientes à quantização DCT.

### 3.4 Experimento 3 — Protocolo de Robustez sob Compressão JPEG
No conjunto de teste isolado (`test`, 108 imagens), todos os modelos treinados são avaliados sob quatro condições idênticas aplicadas em memória via `cv2.imencode('.jpg', ...)`: **Clean (PNG)**, **JPEG $Q=90$**, **JPEG $Q=75$** e **JPEG $Q=50$**.

---

## 4. Experimentos e Discussão

### 4.1 Qualidade Visual dos *Morphs* e Análise Espectral (2D-FFT)
A inspeção visual da grade gerada (`results/figures/sample_morphs.png`) confirma que o uso dos 189 *landmarks* oficiais do FRLL produz alinhamento interno altamente preciso nos olhos, nariz, sobrancelhas e boca, gerando fotografias plausíveis sob exame superficial, embora apresentem sutil suavização da micro-textura da pele e leve *ghosting* na silhueta externa do cabelo — comportamento amplamente documentado para *morphs* OpenCV (Scherhag et al., 2019; Sarkar et al., 2020).

A análise física no domínio da frequência (`results/figures/fft_radial_profile.png`) comprova quantitativamente esse efeito: enquanto nas baixas frequências ($r < 12$ ciclos/224 px) os espectros médios de *Bona Fide* e *Morph* coincidem, a partir de $r \ge 20$ observa-se uma **atenuação sistemática de $-0{,}25$ a $-0{,}38$ na log-potência espectral** das imagens *morphed*, consequência direta do efeito passa-baixas da interpolação bilinear e do *blending* linear.

### 4.2 Experimento 1 — Vulnerabilidade Biométrica (RQ1)
A Tabela 1 resume os resultados da avaliação de vulnerabilidade biométrica (visualizados em `results/figures/score_distributions.png`).

**Tabela 1 — Vulnerabilidade de reconhecedores FaceNet a ataques de *face morphing* (FRLL, 102 sujeitos, 328 *morphs*).**

| Modelo Biométrico | Verif. EER (%) | FMR Alvo (%) | Limiar $\tau$ | FMR Emp. (%) | FNMR (%) | **MMPMR (%)** | Match Individual (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FaceNet (`vggface2`) | 0,06 | 1,0 | 0,5043 | 1,02 | 0,00 | **88,41** | 95,43 |
| FaceNet (`vggface2`) | 0,06 | 0,1 | 0,6552 | 0,12 | 0,00 | **43,90** | 64,02 |
| FaceNet (`casia-webface`) | 0,00 | 1,0 | 0,5523 | 1,02 | 0,00 | **91,77** | 96,49 |
| FaceNet (`casia-webface`) | 0,00 | 0,1 | 0,6506 | 0,12 | 0,00 | **69,51** | 83,38 |

Os números respondem de maneira contundente à **RQ1**: mesmo apresentando desempenho nominal praticamente impecável na verificação entre fotos neutras e sorrindo ($\text{EER} \le 0{,}06\%$, $\text{FNMR} = 0{,}00\%$), ambos os modelos são altamente vulneráveis ao *morphing*. Em $\text{FMR} = 1\%$, cerca de **9 em cada 10 *morphs*** autenticam simultaneamente ambos os progenitores (**88,41%** no `VGGFace2` e **91,77%** no `CASIA-WebFace`). Mesmo elevando o rigor para $\text{FMR} = 0{,}1\%$ (padrão Frontex para *eGates*), **43,90%** (`VGGFace2`) e **69,51%** (`CASIA-WebFace`) dos ataques ainda obtêm sucesso. Destaca-se que o `CASIA-WebFace` — não utilizado na seleção dos pares — sofreu vulnerabilidade ainda superior, descartando viés de seleção e confirmando alta transferibilidade *cross-FR* dos ataques.

### 4.3 Experimentos 2 e 3 — Desempenho S-MAD no Limpo e Robustez sob JPEG (RQ2, RQ3 e RQ4)
Na seleção de hiperparâmetros sobre a validação limpa, o melhor modelo de textura (2A) foi `LinearSVC(C=0.001)` (`Val EER = 0,00%`) e o melhor modelo espectral (2B) foi `RBF-SVC(C=1.0)` (`Val EER = 0,00%`). A Tabela 2 consolida o desempenho no conjunto de teste *subject-disjoint* frente às quatro condições de qualidade (`results/tables/final_comparison.csv`).

**Tabela 2 — Comparação S-MAD no conjunto de teste (*subject-disjoint*, $N=108$) sob PNG limpo e JPEG ($Q \in \{90, 75, 50\}$).**

| Modelo S-MAD | Condição | EER (%) $\downarrow$ | $\text{BPCER}_{10}$ (%) $\downarrow$ | $\text{BPCER}_{20}$ (%) $\downarrow$ | AUC $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| LBP + SVM (2A) | Clean (PNG) | **0,00** | 0,00 | 0,00 | 1,0000 |
| LBP + SVM (2A) | JPEG Q=90 | 10,61 | 10,48 | 11,90 | 0,9567 |
| LBP + SVM (2A) | JPEG Q=75 | 26,19 | 43,33 | 52,62 | 0,8528 |
| LBP + SVM (2A) | JPEG Q=50 | 23,81 | 50,00 | 56,43 | 0,8503 |
| 2D-FFT (2B) | Clean (PNG) | 2,38 | 0,00 | 0,00 | 0,9989 |
| 2D-FFT (2B) | JPEG Q=90 | **4,55** | 0,00 | 2,38 | 0,9957 |
| 2D-FFT (2B) | JPEG Q=75 | **14,29** | 20,00 | 26,19 | 0,9055 |
| 2D-FFT (2B) | JPEG Q=50 | 40,48 | 52,38 | 54,76 | 0,6753 |
| ResNet18 Limpo (2C) | Clean (PNG) | `[GPU]` | `[GPU]` | `[GPU]` | `[GPU]` |
| ResNet18 Limpo (2C) | JPEG Q=90 | `[GPU]` | `[GPU]` | `[GPU]` | `[GPU]` |
| ResNet18 Limpo (2C) | JPEG Q=75 | `[GPU]` | `[GPU]` | `[GPU]` | `[GPU]` |
| ResNet18 Limpo (2C) | JPEG Q=50 | `[GPU]` | `[GPU]` | `[GPU]` | `[GPU]` |
| ResNet18 JPEG-Aug (2C+) | Clean (PNG) | `[GPU]` | `[GPU]` | `[GPU]` | `[GPU]` |
| ResNet18 JPEG-Aug (2C+) | JPEG Q=90 | `[GPU]` | `[GPU]` | `[GPU]` | `[GPU]` |
| ResNet18 JPEG-Aug (2C+) | JPEG Q=75 | `[GPU]` | `[GPU]` | `[GPU]` | `[GPU]` |
| ResNet18 JPEG-Aug (2C+) | JPEG Q=50 | `[GPU]` | `[GPU]` | `[GPU]` | `[GPU]` |

**Análise crítica (RQ2 & RQ3 — modelos clássicos já medidos):**
1. **Ilusão de facilidade em imagens limpas:** Sem compressão (PNG), tanto LBP+SVM ($\text{EER} = 0{,}00\%$) quanto 2D-FFT ($\text{EER} = 2{,}38\%$, $\text{AUC} = 0{,}9989$) discriminam quase perfeitamente os *morphs*, confirmando que micro-textura espacial e atenuação de alta frequência são marcadores poderosos em condições laboratoriais ideais.
2. **Perfis distintos de degradação sob JPEG:**
   - O **LBP+SVM** degrada abruptamente já em compressão leve ($Q=90$: EER salta de `0,00%` para `10,61%`) e estabiliza em patamar elevado em $Q=75$ e $Q=50$ (`26,19%` / `23,81%`, com $\text{BPCER}_{20} > 52\%$, operacionalmente inviável). Isso ocorre porque pequenos ruídos de bloco e quantização alteram imediatamente os padrões binários locais em raios curtos ($R=1,2$).
   - A **2D-FFT** preserva surpreendentemente bem o desempenho em $Q=90$ (`EER = 4,55%`, $\text{AUC} = 0{,}9957$) e supera o LBP em $Q=75$ (`14,29%` vs. `26,19%`), pois o perfil radial ainda captura a diferença de energia nas médias frequências ($r \in [20, 60]$). Contudo, em **$Q=50$**, a quantização agressiva da matriz DCT trunca o espectro de ambas as classes e introduz harmônicos de bloco $8\times 8$, provocando **colapso total da 2D-FFT** ($\text{EER} = 40{,}48\%$, $\text{AUC} = 0{,}6753$).
3. **Discussão dos detectores neurais (RQ4 — completar após execução GPU):** `[PREENCHER APÓS EXECUÇÃO GPU: discutir o comportamento da ResNet18 Limpa (2C) frente a Q=90/75/50 e quantificar a redução de EER e BPCER20 obtida pela ResNet18 JPEG-Aug (2C+), referenciando results/figures/det_clean.png, det_jpeg50.png e eer_vs_jpeg.png]`.

---

## 5. Conclusões e Trabalhos Futuros

Este trabalho demonstrou empiricamente, em um pipeline 100% reprodutível e estritamente *subject-disjoint*, o contraste crítico entre a vulnerabilidade real de sistemas biométricos modernos e a fragilidade de detectores forenses sob degradações cotidianas:
1. Sistemas de reconhecimento facial de alta precisão como o FaceNet (`VGGFace2` e `CASIA-WebFace`, $\text{EER} \le 0{,}06\%$) permanecem severamente expostos a ataques de *face morphing* ($\text{MMPMR}$ entre `88,4%` e `91,8%` em $\text{FMR}=1\%$).
2. Avaliar detectores S-MAD apenas em imagens PNG limpas induz uma falsa sensação de segurança: tanto LBP quanto 2D-FFT atingem $\text{EER} \le 2{,}4\%$ no cenário limpo, mas sofrem colapso acentuado sob JPEG ($Q=75$ e $Q=50$), chegando a $\text{BPCER}_{20} > 54\%$.
3. `[PREENCHER APÓS EXECUÇÃO GPU: conclusão principal sobre a eficácia da extensão 2C+ (ResNet18 com JPEG data augmentation) frente à degradação JPEG]`.

**Limitações e Trabalhos Futuros:** Embora o protocolo garanta isolamento completo de sujeitos, os experimentos principais empregam um único gerador *landmark-based* (OpenCV/Delaunay) em estúdio. Como extensões naturais, recomenda-se: (i) avaliação *cross-generator* utilizando **FRLL-Morphs** (OpenCV vs. WebMorph vs. StyleGAN2 — cujo suporte de ingestão já foi implementado em `src/01_prepare_data.py`); (ii) simulação do canal físico *print-and-scan*; e (iii) combinação de S-MAD com detectores diferenciais (D-MAD) integrados à captura ao vivo em *eGates*.

---

## Referências

- DEBRUINE, L. M.; JONES, B. C. *Face Research Lab London Set*. Figshare Dataset, DOI: `10.6084/m9.figshare.5047666.v5`, 2017.
- FERRARA, M.; FRANCO, A.; MALTONI, D. *The Magic Passport*. In: IEEE International Joint Conference on Biometrics (IJCB), p. 1–7, 2014.
- HE, K. et al. *Deep Residual Learning for Image Recognition*. In: IEEE CVPR, p. 770–778, 2016.
- ICAO. *Doc 9303: Machine Readable Travel Documents — Part 9: Deployment of Biometric Identification and Electronic Storage of Data in eMRTDs*. 2021.
- ISO/IEC 30107-3. *Information Technology — Biometric Presentation Attack Detection — Part 3: Testing and Reporting*. 2017.
- ISO/IEC 20059. *Information Technology — Methodologies to Evaluate the Resistance of Biometric Recognition Systems to Morphing Attacks*. 2025.
- NEUBERT, T. et al. *Extended StirTrace Benchmarking of Biometric and Forensic Qualities of Morphed Face Images*. IET Biometrics, v. 7, n. 4, p. 325–332, 2018.
- RAGHAVENDRA, R.; RAJA, K. B.; BUSCH, C. *Detecting Morphed Face Images*. In: IEEE BTAS, p. 1–7, 2016.
- SARKAR, E. et al. *Vulnerability Analysis of Face Morphing Attacks from Landmarks and Generative Adversarial Networks*. arXiv:2012.05344, 2020.
- SCHERHAG, U. et al. *Biometric Systems under Morphing Attacks: Assessment of Morphing Techniques and Vulnerability Reporting*. In: BIOSIG, p. 1–7, 2017.
- SCHERHAG, U. et al. *Face Recognition Systems Under Morphing Attacks: A Survey*. IEEE Access, v. 7, p. 23012–23026, 2019.
- SCHROFF, F.; KALENICHENKO, D.; PHILBIN, J. *FaceNet: A Unified Embedding for Face Recognition and Clustering*. In: IEEE CVPR, p. 815–823, 2015.
- VENKATESH, S. et al. *Face Morphing Attack Generation and Detection: A Comprehensive Survey*. IEEE Transactions on Technology and Society, v. 2, n. 3, p. 128–145, 2021.
