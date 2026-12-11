# Avaliação de Vulnerabilidade Biométrica e Robustez de Detectores S-MAD contra Ataques de Face Morphing sob Compressão JPEG

**Autor:** José Vanderlei  
**Disciplina:** Segurança da Informação  
**Repositório:** `seguranca-informacao` (seed global = 42, protocolo *subject-disjoint*)

---

## Resumo

Ataques de *face morphing* comprometem a integridade de sistemas de verificação biométrica e documentos eletrônicos de viagem (*eMRTDs*) ao fundir características faciais de dois indivíduos distintos em uma única fotografia de cadastro, permitindo que ambos sejam autenticados com o mesmo documento. Este trabalho conduz uma investigação empírica em duas frentes sobre o *Face Research Lab London Set* (FRLL, 102 sujeitos, 533 amostras alinhadas): (i) quantificação da vulnerabilidade de reconhecedores faciais profundos (*FaceNet / InceptionResnetV1* pré-treinado em `VGGFace2` e `CASIA-WebFace`) por meio da métrica **MMPMR** em limiares operacionais rigorosos ($\text{FMR} = 1\%$ e $0{,}1\%$); e (ii) avaliação comparativa, sob um protocolo estritamente *subject-disjoint*, de detectores *Single-Image Morphing Attack Detection* (S-MAD) pertencentes a três paradigmas — textura espacial (Multi-scale Uniform LBP + SVM), domínio da frequência (Perfil Azimutal da 2D-FFT + SVM) e aprendizado profundo (ResNet18) — acrescidos de uma modificação de treinamento baseada em compressão JPEG estocástica ($Q \in [40, 95]$). Os resultados de vulnerabilidade revelam taxas de sucesso de ataque alarmantes: embora ambos os reconhecedores apresentem verificação nominal quase perfeita ($\text{EER} \le 0{,}04\%$, $\text{FNMR} = 0{,}00\%$), a MMPMR atinge **88,15%** (`VGGFace2`) e **91,49%** (`CASIA-WebFace`) em $\text{FMR} = 1\%$, mantendo-se em **44,38%** e **70,82%** mesmo em $\text{FMR} = 0{,}1\%$. Nos experimentos S-MAD em imagens limpas (PNG), todos os paradigmas obtêm excelente separação ($\text{EER} = 0{,}00\%$ para LBP+SVM e ResNet18 Limpo; $4{,}55\%$ para 2D-FFT). Entretanto, sob compressão JPEG realista ($Q = 50$), os descritores clássicos degradam severamente ($\text{EER} = 21{,}43\%$ e $\text{BPCER}_{20} = 57{,}14\%$ no LBP; $\text{EER} = 35{,}71\%$ e $\text{AUC} = 0{,}7125$ na 2D-FFT), e a ResNet18 treinada apenas em PNG sobe para $\text{EER} = 6{,}06\%$ ($\text{BPCER}_{20} = 6{,}43\%$). Em contrapartida, a extensão proposta (**ResNet18 JPEG-Aug**) recupera integralmente a robustez nos cenários comprimidos — reduzindo a EER em $Q=75$ para **1,52%** e zerando o erro em $Q=50$ (**$\text{EER} = 0{,}00\%$**, **$\text{BPCER}_{20} = 0{,}00\%$**, **$\text{AUC} = 1{,}0000$**) — com impacto mínimo na condição limpa ($\text{EER} = 2{,}38\%$, $\text{BPCER}_{20} = 0{,}00\%$, $\text{AUC} = 0{,}9993$).

**Palavras-chave:** *Face Morphing*, Vulnerabilidade Biométrica, MMPMR, S-MAD, Compressão JPEG, ISO/IEC 30107-3, ISO/IEC 20059.

---

## 1. Introdução

A verificação biométrica facial consolidou-se como um dos principais mecanismos de autenticação em infraestrutura crítica, sendo amplamente empregada em portões automatizados de controle fronteiriço (*Automatic Border Control* — *eGates*), na emissão de passaportes eletrônicos (*electronic Machine Readable Travel Documents* — eMRTDs, especificados pelo ICAO Doc 9303) e em processos digitais de cadastro e conformidade financeira (*Know Your Customer* — KYC). O avanço de redes neurais profundas para extração de representações faciais levou as taxas de erro de verificação em condições controladas a patamares próximos de zero. Paradoxalmente, essa alta confiabilidade operacional ampliou o impacto potencial de ataques direcionados à etapa de cadastramento (*enrollment*), nos quais a imagem de referência armazenada no documento oficial é manipulada antes de sua emissão.

Entre essas ameaças, o ataque de ***face morphing*** ocupa posição de destaque pela facilidade de execução e pela gravidade das consequências de segurança. Introduzido formalmente por Ferrara, Franco e Maltoni (2014) sob o conceito de *"The Magic Passport"*, o ataque consiste em combinar geometricamente e fotometricamente as fotografias de dois indivíduos distintos — tipicamente um cúmplice sem antecedentes ou restrições legais e um indivíduo procurado ou impedido de viajar — produzindo uma única fotografia sintética de aparência natural. Quando essa imagem é aceita no processo de emissão do documento, o passaporte legítimo passa a armazenar um vetor biométrico intermediário suficientemente próximo de ambos os progenitores. Como resultado, o cúmplice obtém o documento legalmente e o segundo indivíduo consegue utilizá-lo para transpor fronteiras ou autenticar-se em sistemas automáticos, burlando listas de vigilância e quebrando o princípio fundamental da biometria de associação unívoca entre documento e titular (Scherhag et al., 2019).

No cenário operacional real, a superfície de ataque varia conforme o fluxo de captura fotográfica adotado por cada jurisdição ou serviço. Embora países como o Brasil mitiguem parte significativa desse risco na emissão de passaportes ao exigir captura fotográfica ao vivo em postos oficiais sob supervisão de agentes, diversos países europeus, processos consulares de visto, sistemas de renovação *online* e plataformas remotas de *onboarding* bancário ainda aceitam fotografias impressas ou digitais submetidas diretamente pelo requerente (Venkatesh et al., 2021). Nessas situações, a inspeção visual humana mostra-se comprovadamente insuficiente, uma vez que avaliadores humanos — mesmo treinados — apresentam elevadas taxas de erro ao tentar distinguir *morphs* bem alinhados de fotografias autênticas (Ferrara et al., 2014; Scherhag et al., 2019).

Como contramedida automatizada, a literatura divide a detecção de ataques de *morphing* (*Morphing Attack Detection* — MAD) em duas frentes: a detecção diferencial (D-MAD), que compara a foto do documento a uma captura ao vivo confiável obtida no momento da verificação, e a detecção por imagem única (***Single-Image MAD* — S-MAD**), que analisa exclusivamente a fotografia submetida durante o pedido de emissão do documento, antes mesmo que o documento fraudado seja produzido (Scherhag et al., 2019). Embora detectores S-MAD apresentem resultados expressivos em bancos laboratoriais armazenados sem perdas (PNG), sua implantação prática esbarra em um obstáculo severo: portais web de submissão e especificações de armazenamento em chips RFID de eMRTDs impõem limites estritos de tamanho de arquivo, submetendo as fotografias a compressão JPEG com perdas (ICAO Doc 9303; Neubert et al., 2018). A quantização de coeficientes da Transformada Discreta do Cosseno (DCT) atua como um filtro passa-baixas que apaga exatamente os vestígios sutis de micro-textura e de atenuação espectral nos quais muitos detectores se apoiam.

Diante desse contexto, este trabalho conduz uma avaliação empírica controlada e reprodutível orientada por quatro questões norteadoras:
1. Qual é o grau real de vulnerabilidade de sistemas modernos de reconhecimento facial (*FaceNet* pré-treinado em `VGGFace2` e `CASIA-WebFace`) frente a ataques de *face morphing*, quantificado em limiares operacionais rigorosos de $\text{FMR} = 1\%$ e $0{,}1\%$?
2. Sob um protocolo estritamente *subject-disjoint*, qual é o desempenho comparativo em imagens limpas (PNG) entre detectores S-MAD representantes de três paradigmas distintos — textura espacial (Multi-scale Uniform LBP + SVM), domínio da frequência (Perfil Azimutal da 2D-FFT + SVM) e aprendizado profundo (ResNet18)?
3. De que maneira a compressão JPEG em diferentes níveis de qualidade ($Q \in \{90, 75, 50\}$) degrada o desempenho operacional de cada um desses paradigmas?
4. O treinamento do detector neural (ResNet18) com *data augmentation* baseado em compressão JPEG estocástica ($Q \in [40, 95]$) é capaz de recuperar a robustez em cenários comprimidos sem comprometer a acurácia em imagens limpas?

---

## 2. Revisão da Literatura

### 2.1 Ataques de *Face Morphing* e Vulnerabilidade Biométrica
A geração clássica de imagens *morphed* baseada em pontos fiduciais (*landmark-based morphing*), popularizada no contexto biométrico por Ferrara et al. (2014), envolve quatro etapas principais: (i) detecção ou anotação de pontos anatômicos correspondentes nas faces de origem $A$ e $B$ (olhos, sobrancelhas, nariz, lábios e contorno facial); (ii) cálculo da geometria intermediária $P_M = (1-\alpha)P_A + \alpha P_B$, com fator de mistura tipicamente definido em $\alpha = 0{,}5$ para equilibrar a contribuição de ambas as identidades; (iii) triangulação de Delaunay sobre $P_M$ acompanhada de deformação afim (*affine warping*) de cada triângulo das imagens $A$ e $B$ para o espaço geométrico comum; e (iv) combinação linear das intensidades de pixel (*alpha blending*). Embora arquiteturas generativas como GANs e modelos de difusão também sejam exploradas recentemente (Sarkar et al., 2020; Venkatesh et al., 2021), métodos baseados em *landmarks* permanecem altamente relevantes por preservarem com fidelidade a identidade biométrica de ambos os progenitores e apresentarem elevadas taxas de sucesso contra reconhecedores modernos.

Para mensurar objetivamente a suscetibilidade de um sistema de reconhecimento facial a esse ataque, Scherhag et al. (2017) propuseram a métrica **MMPMR** (*Mated Morph Presentation Match Rate*). Diferentemente de comparações biométricas usuais, um ataque de *morphing* somente cumpre seu propósito se o documento $M(A, B)$ for aceito simultaneamente para o sujeito $A$ e para o sujeito $B$ sob o mesmo limiar de decisão $\tau$:

$$\text{MMPMR}(\tau) = \frac{1}{M} \sum_{m=1}^{M} \mathbb{I}\!\left[\min\!\left(s(M_m, P_{A_m}),\; s(M_m, P_{B_m})\right) \ge \tau\right]$$

onde $s(\cdot,\cdot)$ denota a pontuação de similaridade entre a imagem de cadastro $M_m$ e as respectivas capturas *probe* $P_{A_m}$ e $P_{B_m}$, e $\tau$ é calibrado sobre comparações de impostores (*non-mated*) em taxas de falsa aceitação padronizadas (tipicamente $\text{FMR} = 1\%$ ou $\text{FMR} = 0{,}1\%$, conforme diretrizes da Frontex para controles fronteiriços automatizados).

Estudos abrangentes de Scherhag et al. (2019) e Sarkar et al. (2020) evidenciaram dois aspectos metodológicos determinantes na construção de benchmarks confiáveis. Primeiro, o pareamento aleatório de indivíduos gera *morphs* com fortes artefatos geométricos e baixa semelhança biométrica, subestimando a ameaça real e facilitando artificialmente a detecção; um atacante real seleciona cúmplices do mesmo gênero e com elevada similaridade facial. Segundo, ao avaliar detectores de *morphing*, é indispensável adotar particionamento estritamente ***subject-disjoint***, garantindo que nenhum indivíduo presente no treinamento apareça na validação ou no teste — nem como imagem *bona fide*, nem como progenitor de um *morph* — de modo a impedir que classificadores memorizem identidades em vez de artefatos de manipulação.

### 2.2 Paradigmas de Detecção S-MAD
Conforme a taxonomia consolidada por Venkatesh et al. (2021), os detectores S-MAD exploram diferentes assinaturas deixadas pelo processo de geração e podem ser agrupados em três grandes paradigmas complementares:
1. **Descritores de Micro-Textura Espacial:** Introduzidos na detecção de *morphing* por Raghavendra, Raja e Busch (2016) com o uso de *Local Binary Patterns* (LBP) e BSIF acoplados a SVMs. A hipótese física é que a interpolação bilinear durante o *warping* e a média fotométrica suavizam poros da pele, micro-bordas e o ruído característico do sensor da câmera, alterando a distribuição estatística dos padrões locais de intensidade.
2. **Análise no Domínio da Frequência:** Sob a ótica de processamento de sinais, a interpolação espacial e o *blending* atuam como um filtro passa-baixas bidimensional. Ao transformar a imagem para o domínio da frequência via Transformada Rápida de Fourier 2D (2D-FFT) e calcular o perfil azimutal do espectro de potência, imagens *morphed* tendem a exibir redução sistemática de energia nas médias e altas frequências em comparação a fotografias autênticas (Neubert et al., 2018; Venkatesh et al., 2021).
3. **Redes Neurais Convolucionais (CNNs):** Modelos profundos pré-treinados em grandes bases visuais (como a família ResNet, He et al., 2016) e ajustados via *transfer learning* aprendem representações hierárquicas que combinam anomalias locais de textura nas camadas iniciais com inconsistências estruturais e geométricas de médio alcance (tais como desalinhamentos sutis na região ocular, contornos duplicados e *ghosting* periférico na linha do cabelo) nas camadas mais profundas (Venkatesh et al., 2021).

### 2.3 Compressão JPEG e Normatização da Avaliação
Um dos maiores desafios para a adoção prática de sistemas S-MAD é a sensibilidade a operações legítimas de pós-processamento. No estudo *Extended StirTrace*, Neubert et al. (2018) demonstraram que a compressão JPEG e o redimensionamento degradam drasticamente a separabilidade forense de imagens *morphed*, ao mesmo tempo em que preservam quase intacta a capacidade do *morph* de enganar o sistema de reconhecimento facial. Fisicamente, a compressão JPEG divide a imagem em blocos de $8\times 8$ pixels, aplica a DCT e quantiza severamente os coeficientes de alta frequência; isso atenua o ruído de sensor das fotos *bona fide* (aproximando seu espectro ao de um *morph*) e introduz artefatos periódicos de bloco em ambas as classes. Como mitigação, a literatura recomenda expor detectores neurais a degradações simuladas durante o treinamento (*data augmentation*), induzindo invariância à quantização DCT (Venkatesh et al., 2021).

Por fim, para assegurar comparabilidade rigorosa entre métodos, a avaliação de detectores S-MAD é regida pelas normas internacionais **ISO/IEC 30107-3** (detecção de ataques de apresentação biométrica) e **ISO/IEC 20059** (avaliação específica de resistência a ataques de *morphing*). Essas normas definem duas taxas de erro fundamentais: **APCER/MACER** (*Attack/Morphing Attack Presentation Classification Error Rate*), proporção de ataques classificados erroneamente como autênticos, e **BPCER** (*Bona Fide Presentation Classification Error Rate*), proporção de apresentações legítimas rejeitadas como ataque. Como resumo de desempenho, reportam-se a **EER** (*Equal Error Rate*, ponto em que $\text{APCER}=\text{BPCER}$), os pontos operacionais **$\text{BPCER}_{10}$** (BPCER quando $\text{APCER}=10\%$) e **$\text{BPCER}_{20}$** (BPCER quando $\text{APCER}=5\%$), a área sob a curva ROC (**AUC**) e as **curvas DET** (*Detection Error Trade-off*).

---

## 3. Metodologia

### 3.1 Conjunto de Dados, Geração de *Morphs* e Protocolo *Subject-Disjoint*
Utilizou-se o ***Face Research Lab London Set* (FRLL v5)** (DeBruine & Jones, 2017; licença CC BY 4.0), composto por **102 adultos** (53 do gênero masculino e 49 do feminino) capturados em ambiente controlado de estúdio (1350×1350 px), contendo para cada sujeito uma foto frontal neutra (`*_03.jpg`), uma foto frontal sorrindo (`*_08.jpg`), metadados demográficos e **189 *landmarks* faciais anotados manualmente** (`.tem`).

Para eliminar qualquer possibilidade de vazamento de identidade (*identity leakage*), o particionamento **60% treino / 20% validação / 20% teste** (estratificado por gênero, `seed = 42`) foi aplicado **ao nível dos sujeitos antes da seleção de pares de morphing**:
- **Treino (`train`):** 61 sujeitos → 122 *bona fide* + 202 *morphs* = **324 imagens**;
- **Validação (`val`):** 20 sujeitos → 40 *bona fide* + 61 *morphs* = **101 imagens**;
- **Teste (`test`):** 21 sujeitos → 42 *bona fide* + 66 *morphs* = **108 imagens**;
- **Total:** **533 imagens** (204 *bona fide* + 329 *morphs*), com interseção **estritamente nula** de sujeitos (`subject_a` e `subject_b`) entre quaisquer pares de partições (verificada via asserções automatizadas em `pytest`).

Dentro de cada partição, extraíram-se *embeddings* L2-normalizados das faces neutras usando `InceptionResnetV1(pretrained='vggface2')` para selecionar os `top-5` vizinhos mais similares do mesmo gênero por sujeito (removendo duplicatas simétricas $(A,B)/(B,A)$). Cada *morph* ($\alpha = 0{,}5$) foi gerado via triangulação de Delaunay (`scipy.spatial.Delaunay`) sobre os 189 *landmarks* oficiais acrescidos de 8 pontos de borda, seguida de *warp* afim OpenCV (`INTER_LINEAR`, `BORDER_REFLECT_101`) e acumulação ponderada anti-costura. Todas as 533 faces (*bona fide* e *morphs*) foram recortadas de forma idêntica via `MTCNN` em caixa quadrada centralizada (`scale_factor = 1.28`, preservando razão de aspecto 1:1), redimensionadas para `224×224` px e armazenadas em PNG sem perdas (`results/figures/sample_morphs.png`).

### 3.2 Experimento 1 — Protocolo de Vulnerabilidade Biométrica
Avaliaram-se dois sistemas de reconhecimento facial `InceptionResnetV1` (Schroff et al., 2015): `vggface2` (modelo principal) e `casia-webface` (modelo independente do processo de pareamento, avaliando transferência *cross-FR*). Seguindo Sarkar et al. (2020), utilizaram-se imagens `neutral` ou `morph(A, B)` como documento de cadastro (*enrolment*) e imagens `smiling` como captura ao vivo (*probe*), construindo:
1. **102 comparações genuínas (*mated*):** `neutral(A)` vs. `smiling(A)`;
2. **5.108 comparações de impostores (*non-mated*, mesmo gênero):** `neutral(A)` vs. `smiling(B)`, $A \neq B$;
3. **329 ataques de *morph*:** $\min(\text{sim}(M(A,B), \text{smiling}(A)),\; \text{sim}(M(A,B), \text{smiling}(B)))$.

A similaridade foi medida pelo produto escalar (cosseno) de *embeddings* unitários (512-d). Os limiares $\tau$ foram calibrados empiricamente sobre os impostores em $\text{FMR} = 1\%$ e $\text{FMR} = 0{,}1\%$.

### 3.3 Experimentos 2A, 2B, 2C e 2C+ — Detectores S-MAD
- **2A — Multi-scale Uniform LBP + SVM (`src/03_smad_lbp.py`):** Converte a face para escala de cinza e extrai histogramas normalizados de Uniform LBP em três escalas ($R \in \{1, 2, 3\}$, $P = 8R$) sobre grade espacial $4\times 4$ (vetor de 864 atributos). O `StandardScaler` é ajustado exclusivamente no treino; hiperparâmetros de `LinearSVC` e `SVC(rbf)` (`class_weight='balanced'`) são escolhidos pelo menor EER na validação.
- **2B — Perfil Azimutal da 2D-FFT + SVM/RF (`src/04_smad_fft.py`):** Remove o valor médio da imagem em escala de cinza, aplica janela de Hann 2D (suprimindo vazamento espectral nas bordas), calcula o log-espectro de potência $\log(1 + |F(u,v)|^2)$ centralizado e agrega a média radial em 112 anéis concêntricos de frequência. Compara `RBF-SVC`, `LinearSVC` e `RandomForestClassifier` na validação.
- **2C — ResNet18 Limpo (`src/05_smad_cnn.py`):** *Fine-tuning* da `ResNet18` pré-treinada na ImageNet com cabeça `Dropout(0.3) -> Linear(512, 1)`, função de perda `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)`, otimizador `AdamW` ($\text{lr}=10^{-4}$, $\text{wd}=10^{-4}$), `CosineAnnealingLR` (até 25 épocas), *early stopping* (paciência 7) monitorando EER (e desempate por menor perda) na validação e apenas *horizontal flip* ($p=0{,}5$) no treino.
- **2C+ — ResNet18 com *JPEG Data Augmentation* (`src/05_smad_cnn.py`):** Arquitetura, seed e hiperparâmetros idênticos ao 2C, acrescentando compressão JPEG estocástica em memória ($Q \sim \mathcal{U}\{40, \dots, 95\}$ com probabilidade $p = 0{,}75$) durante o treinamento, forçando a rede a abandonar pistas frágeis de alta frequência em favor de indícios estruturais resilientes à quantização DCT.

### 3.4 Experimento 3 — Protocolo de Robustez sob Compressão JPEG
No conjunto de teste isolado (`test`, 108 imagens: 42 *bona fide* e 66 *morphs*), todos os quatro modelos treinados foram avaliados sob quatro condições idênticas aplicadas em memória via `cv2.imencode('.jpg', ...)`: **Clean (PNG)**, **JPEG $Q=90$**, **JPEG $Q=75$** e **JPEG $Q=50$**.

---

## 4. Experimentos e Discussão

### 4.1 Qualidade Visual dos *Morphs* e Análise Espectral (2D-FFT)
A inspeção visual da grade gerada (`results/figures/sample_morphs.png`) confirma que o uso dos 189 *landmarks* oficiais do FRLL produz alinhamento interno altamente preciso nos olhos, nariz, sobrancelhas e boca, gerando fotografias plausíveis sob exame superficial, embora apresentem sutil suavização da micro-textura da pele e leve *ghosting* na silhueta externa do cabelo — comportamento amplamente documentado para *morphs* OpenCV (Scherhag et al., 2019; Sarkar et al., 2020).

A análise física no domínio da frequência (`results/figures/fft_radial_profile.png`) comprova quantitativamente esse efeito: enquanto nas baixas frequências ($r < 12$ ciclos/224 px) os espectros médios de *Bona Fide* e *Morph* coincidem, a partir de $r \ge 20$ observa-se uma **atenuação sistemática de $-0{,}25$ a $-0{,}38$ na log-potência espectral** das imagens *morphed*, consequência direta do efeito passa-baixas da interpolação bilinear e do *blending* linear.

### 4.2 Experimento 1 — Vulnerabilidade Biométrica
A Tabela 1 resume os resultados da avaliação de vulnerabilidade biométrica (visualizados em `results/figures/score_distributions.png`).

**Tabela 1 — Vulnerabilidade de reconhecedores FaceNet a ataques de *face morphing* (FRLL, 102 sujeitos, 329 *morphs*).**

| Modelo Biométrico | Verif. EER (%) | FMR Alvo (%) | Limiar $\tau$ | FMR Emp. (%) | FNMR (%) | **MMPMR (%)** | Match Individual (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FaceNet (`vggface2`) | 0,04 | 1,0 | 0,5041 | 1,02 | 0,00 | **88,15** | 93,62 |
| FaceNet (`vggface2`) | 0,04 | 0,1 | 0,6524 | 0,12 | 0,00 | **44,38** | 64,44 |
| FaceNet (`casia-webface`) | 0,00 | 1,0 | 0,5517 | 1,02 | 0,00 | **91,49** | 95,44 |
| FaceNet (`casia-webface`) | 0,00 | 0,1 | 0,6460 | 0,12 | 0,00 | **70,82** | 82,22 |

Os resultados evidenciam uma suscetibilidade severa: mesmo apresentando desempenho nominal praticamente impecável na verificação entre fotos neutras e sorrindo ($\text{EER} \le 0{,}04\%$, $\text{FNMR} = 0{,}00\%$), ambos os modelos são altamente vulneráveis ao *morphing*. Em $\text{FMR} = 1\%$, cerca de **9 em cada 10 *morphs*** autenticam simultaneamente ambos os progenitores (**88,15%** no `VGGFace2` e **91,49%** no `CASIA-WebFace`). Mesmo elevando o rigor para $\text{FMR} = 0{,}1\%$ (padrão Frontex para *eGates*), **44,38%** (`VGGFace2`) e **70,82%** (`CASIA-WebFace`) dos ataques ainda obtêm sucesso. Destaca-se que o `CASIA-WebFace` — não utilizado na seleção dos pares — sofreu vulnerabilidade ainda superior, descartando viés de seleção e confirmando alta transferibilidade *cross-FR* dos ataques.

### 4.3 Experimentos 2 e 3 — Desempenho S-MAD no Limpo e Robustez sob JPEG
Na seleção de hiperparâmetros sobre a validação limpa, o melhor modelo de textura (2A) foi `LinearSVC(C=0.001)` (`Val EER = 0,00%`) e o melhor modelo espectral (2B) foi `RBF-SVC(C=0.01)` (`Val EER = 0,00%`). No treinamento neural em GPU (`results/figures/cnn_training_curves.png`), tanto **ResNet18 Limpo (2C)** quanto **ResNet18 JPEG-Aug (2C+)** convergiram rapidamente e atingiram seu melhor checkpoint na **época 8** (`val_EER = 0,00%`, `val_AUC = 1,0000`, `val_loss = 0,00445` para 2C e `0,01026` para 2C+), interrompendo na época 15 por *early stopping*.

A Tabela 2 consolida o desempenho de todos os quatro detectores no conjunto de teste *subject-disjoint* frente às quatro condições de qualidade (`results/tables/final_comparison.csv`).

**Tabela 2 — Comparação S-MAD no conjunto de teste (*subject-disjoint*, $N=108$) sob PNG limpo e JPEG ($Q \in \{90, 75, 50\}$).**

| Modelo S-MAD | Condição | EER (%) $\downarrow$ | $\text{BPCER}_{10}$ (%) $\downarrow$ | $\text{BPCER}_{20}$ (%) $\downarrow$ | AUC $\uparrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| LBP + SVM (2A) | Clean (PNG) | **0,00** | 0,00 | 0,00 | 1,0000 |
| LBP + SVM (2A) | JPEG Q=90 | 9,52 | 9,52 | 9,52 | 0,9607 |
| LBP + SVM (2A) | JPEG Q=75 | 23,81 | 40,00 | 54,29 | 0,8604 |
| LBP + SVM (2A) | JPEG Q=50 | 21,43 | 47,14 | 57,14 | 0,8561 |
| 2D-FFT (2B) | Clean (PNG) | 4,55 | 0,00 | 1,67 | 0,9971 |
| 2D-FFT (2B) | JPEG Q=90 | 9,52 | 8,10 | 9,52 | 0,9827 |
| 2D-FFT (2B) | JPEG Q=75 | 19,05 | 24,76 | 28,57 | 0,8604 |
| 2D-FFT (2B) | JPEG Q=50 | 35,71 | 48,10 | 52,38 | 0,7125 |
| ResNet18 Limpo (2C) | Clean (PNG) | **0,00** | 0,00 | 0,00 | 1,0000 |
| ResNet18 Limpo (2C) | JPEG Q=90 | **2,38** | 0,00 | 0,00 | 0,9986 |
| ResNet18 Limpo (2C) | JPEG Q=75 | 3,03 | 0,00 | 2,38 | 0,9968 |
| ResNet18 Limpo (2C) | JPEG Q=50 | 6,06 | 2,38 | 6,43 | 0,9935 |
| ResNet18 JPEG-Aug (2C+) | Clean (PNG) | 2,38 | 0,00 | 0,00 | 0,9993 |
| ResNet18 JPEG-Aug (2C+) | JPEG Q=90 | **2,38** | 0,00 | 0,00 | 0,9989 |
| ResNet18 JPEG-Aug (2C+) | JPEG Q=75 | **1,52** | **0,00** | **0,00** | **0,9996** |
| ResNet18 JPEG-Aug (2C+) | JPEG Q=50 | **0,00** | **0,00** | **0,00** | **1,0000** |

**Análise crítica:**
1. **Desempenho em condição limpa (`det_clean.png`):** Em PNG sem compressão, todos os paradigmas discriminam com altíssima eficácia: **LBP+SVM (2A)** e **ResNet18 Limpo (2C)** atingem separação perfeita ($\text{EER} = 0{,}00\%$, $\text{AUC} = 1{,}0000$), seguidos por **ResNet18 JPEG-Aug (2C+)** ($\text{EER} = 2{,}38\%$, $\text{BPCER}_{20} = 0{,}00\%$, $\text{AUC} = 0{,}9993$) e **2D-FFT (2B)** ($\text{EER} = 4{,}55\%$, $\text{AUC} = 0{,}9971$). Esses números mostram por que benchmarks restritos a imagens sem compressão frequentemente mascaram a fragilidade dos descritores clássicos.
2. **Colapso dos paradigmas clássicos sob compressão JPEG (`eer_vs_jpeg.png` e `det_jpeg50.png`):**
   - O **LBP+SVM (2A)** sofre salto abrupto já em $Q=90$ (`EER = 9,52%`) e atinge patamares operacionalmente inviáveis em $Q=75$ e $Q=50$ (`EER = 23,81%` / `21,43%`, com $\text{BPCER}_{20} = 57{,}14\%$, rejeitando mais da metade dos usuários legítimos para manter APCER em 5%). Isso ocorre porque a quantização DCT altera diretamente os padrões locais de intensidade em raios curtos ($R=1, 2$).
   - A **2D-FFT (2B)** degrada progressivamente de `4,55%` (PNG) → `9,52%` ($Q=90$) → `19,05%` ($Q=75$) e **colapsa em $Q=50$** (**$\text{EER} = 35{,}71\%$**, **$\text{AUC} = 0{,}7125$**), pois a quantização severa trunca as altas frequências de *bona fides* e *morphs* simultaneamente e injeta harmônicos periódicos de bloco $8\times 8$, destruindo a separação espectral.
   - Em contraste, mesmo sem ver JPEG no treino, a **ResNet18 Limpa (2C)** mostra resiliência muito superior aos métodos *handcrafted*, mantendo $\text{AUC} = 0{,}9935$ em $Q=50$; porém ainda apresenta degradação monotônica clara: sua EER sobe de `0,00%` (PNG) para `2,38%` ($Q=90$), `3,03%` ($Q=75$) e **`6,06%`** ($Q=50$), com $\text{BPCER}_{20}$ atingindo **`6,43%`**.
3. **Eficácia da mitigação via *JPEG Data Augmentation*:** A comparação controlada entre **2C** e **2C+** (arquitetura, seed e hiperparâmetros idênticos) confirma o ganho de robustez:
   - Sob compressão moderada ($Q=75$), a **ResNet18 JPEG-Aug (2C+)** reduz a EER pela metade (`3,03%` → **`1,52%`**) e elimina o erro em $\text{BPCER}_{20}$ (`2,38%` → **`0,00%`**).
   - Sob compressão severa ($Q=50$), **2C+ reduz a EER de `6,06%` para `0,00%`** e **$\text{BPCER}_{20}$ de `6,43%` para `0,00%`** ($\text{AUC} = 1{,}0000$), como ilustrado na curva DET (`results/figures/det_jpeg50.png`).
   - O *trade-off* em imagens PNG limpas é mínimo: a EER passa de `0,00%` para `2,38%` (correspondente a 1 amostra *bona fide* em 42), mantendo intactos $\text{BPCER}_{10} = 0{,}00\%$, $\text{BPCER}_{20} = 0{,}00\%$ e $\text{AUC} = 0{,}9993$. Ademais, nas curvas de treinamento (`results/figures/cnn_training_curves.png`), nota-se maior oscilação da perda de validação de 2C+ após a convergência inicial devido à estocasticidade do JPEG, evidenciando o papel crucial do *early stopping* na seleção do melhor modelo (época 8).

---

## 5. Conclusões e Trabalhos Futuros

Este trabalho demonstrou empiricamente, em um pipeline 100% reprodutível e estritamente *subject-disjoint*, o contraste crítico entre a vulnerabilidade real de sistemas biométricos modernos e a robustez desigual de diferentes paradigmas S-MAD frente à compressão JPEG:
1. Sistemas de reconhecimento facial de altíssima acurácia nominal como o FaceNet (`VGGFace2` e `CASIA-WebFace`, $\text{EER} \le 0{,}04\%$) permanecem severamente expostos a ataques de *face morphing*, com **MMPMR de 88,15% a 91,49%** em $\text{FMR}=1\%$ e de **44,38% a 70,82%** em $\text{FMR}=0{,}1\%$.
2. Avaliar detectores S-MAD apenas em imagens PNG limpas induz uma falsa sensação de segurança: tanto **LBP+SVM** (`0,00%` → `21,43%` EER) quanto **2D-FFT** (`4,55%` → `35,71%` EER) perdem rapidamente eficácia operacional sob compressão JPEG ($Q=75$ e $Q=50$), ultrapassando `52%` em $\text{BPCER}_{20}$.
3. Redes convolucionais profundas (**ResNet18**) superam amplamente descritores clássicos sob compressão graças a pistas estruturais de médio alcance, e a introdução de ***JPEG data augmentation* estocástica ($Q \in [40, 95]$)** durante o treinamento elimina completamente a degradação remanescente da ResNet18 em $Q=50$ (`6,06%` → **`0,00%`** EER; `6,43%` → **`0,00%`** $\text{BPCER}_{20}$), mantendo $\text{AUC} = 0{,}9993$ em imagens limpas.

**Limitações e Trabalhos Futuros:** Embora o protocolo garanta isolamento completo de sujeitos, os experimentos empregam um único gerador *landmark-based* (OpenCV/Delaunay) em ambiente de estúdio (FRLL, $N=108$ no teste). Como extensões naturais, recomenda-se: (i) validação cruzada em múltiplos *folds* por sujeito para maior resolução estatística; (ii) avaliação *cross-generator* utilizando **FRLL-Morphs** (OpenCV vs. WebMorph vs. StyleGAN2 — cujo suporte de ingestão já foi implementado em `src/01_prepare_data.py`); (iii) simulação do canal físico *print-and-scan* e redimensionamento de portais web; e (iv) fusão de S-MAD robusto com detectores diferenciais (D-MAD) integrados à captura ao vivo em *eGates*.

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
