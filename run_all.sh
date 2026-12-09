#!/usr/bin/env bash
# Executa todo o pipeline experimental (Tasks 1 a 6) desacoplado do terminal via nohup.
#
# Uso na workstation Linux:
#   ./run_all.sh                       # roda em background com nohup (env conda: smad-gpu)
#   CONDA_ENV=meu_env ./run_all.sh     # usa outro nome de ambiente conda
#   ./run_all.sh --fg                  # roda em primeiro plano (usado internamente pelo nohup)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONDA_ENV="${CONDA_ENV:-smad-gpu}"
NUM_WORKERS="${NUM_WORKERS:-4}"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"

# Se nao recebeu --fg, relanca a si mesmo com nohup desacoplado do terminal
if [[ "${1:-}" != "--fg" ]]; then
    TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
    LOG_FILE="$LOG_DIR/pipeline_${TIMESTAMP}.log"
    PID_FILE="$LOG_DIR/pipeline.pid"

    nohup bash "$SCRIPT_DIR/run_all.sh" --fg > "$LOG_FILE" 2>&1 < /dev/null &
    PID=$!
    echo "$PID" > "$PID_FILE"

    echo "Pipeline iniciado em background (nohup)."
    echo "  PID : $PID (salvo em $PID_FILE)"
    echo "  Log : $LOG_FILE"
    echo ""
    echo "Comandos uteis:"
    echo "  Acompanhar log : tail -f \"$LOG_FILE\""
    echo "  Ver status     : ps -p $PID -o pid,etime,cmd"
    echo "  Interromper    : kill $PID"
    exit 0
fi

# ==============================================================================
# Execucao real do pipeline (em background sob nohup)
# ==============================================================================
export PYTHONUNBUFFERED=1

log() {
    echo "[$(date +"%Y-%m-%d %H:%M:%S")] $*"
}

log "=== Iniciando pipeline completo em $(hostname) ==="
log "Diretorio: $SCRIPT_DIR"

# Ativa o ambiente Conda caso ainda nao esteja ativo
if [[ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]]; then
    if command -v conda >/dev/null 2>&1; then
        CONDA_BASE="$(conda info --base)"
        # shellcheck disable=SC1091
        source "$CONDA_BASE/etc/profile.d/conda.sh"
        conda activate "$CONDA_ENV"
        log "Ambiente conda ativado: $CONDA_DEFAULT_ENV ($(which python))"
    else
        log "Aviso: comando 'conda' nao encontrado no PATH; usando python atual ($(which python))."
    fi
else
    log "Ambiente conda ja ativo: $CONDA_DEFAULT_ENV ($(which python))"
fi

# Detecta GPU CUDA automaticamente
DEVICE_ARGS=(--device cpu)
if python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    GPU_NAME="$(python -c "import torch; print(torch.cuda.get_device_name(0))")"
    log "GPU CUDA detectada: $GPU_NAME"
    DEVICE_ARGS=(--device cuda --amp --num-workers "$NUM_WORKERS")
else
    log "Nenhuma GPU CUDA detectada; executando ResNet18 em CPU."
fi

run_step() {
    local title="$1"
    shift
    log "------------------------------------------------------------"
    log "INICIO: $title"
    log "Comando: $*"
    local start_ts
    start_ts="$(date +%s)"
    "$@"
    local end_ts
    end_ts="$(date +%s)"
    log "FIM: $title ($((end_ts - start_ts))s)"
}

run_step "Testes unitarios (pytest)" \
    python -m pytest -v

run_step "Task 1 - Preparacao de dados FRLL, morphs e split subject-disjoint" \
    python -m src.01_prepare_data

run_step "Task 2 - Experimento 1: Vulnerabilidade biometrica (FaceNet + MMPMR)" \
    python -m src.02_eval_vulnerability

run_step "Task 3 - Experimento 2A: S-MAD LBP + SVM" \
    python -m src.03_smad_lbp

run_step "Task 4 - Experimento 2B: S-MAD 2D-FFT + SVM/RF" \
    python -m src.04_smad_fft

run_step "Task 5 - Experimentos 2C & 2C+: ResNet18 Limpo vs. JPEG-Aug" \
    python -m src.05_smad_cnn "${DEVICE_ARGS[@]}"

run_step "Task 6 - Experimento 3: Robustez JPEG (Q=90, 75, 50) e curvas DET" \
    python -m src.06_eval_robustness --require-all

log "============================================================"
log "PIPELINE CONCLUIDO COM SUCESSO!"
log "Tabela consolidada: $SCRIPT_DIR/results/tables/final_comparison.md"
cat "$SCRIPT_DIR/results/tables/final_comparison.md"
