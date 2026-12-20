#!/bin/bash

# =============================================================================
# run.sh — Script principal para execução de simulações de Federated Learning
#
# Uso: ./run.sh [opções]
# Execute ./run.sh --help para ver todos os argumentos disponíveis.
# =============================================================================

# Define script directory for cross-platform path resolution
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
cd "$SCRIPT_DIR" || exit 1

# Hugging Face: modo offline por padrão para evitar chamadas de rede redundantes a cada cliente/servidor
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
export TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-0}

# Previne que o PyTorch tente usar todos os núcleos (100+ threads) para cada um dos clientes, o que causa Thrashing
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# Compilador C: necessário para o Triton (JIT de kernels CUDA em modelos Transformers)
# if [ -z "$CC" ] && ! command -v cc &>/dev/null && ! command -v gcc &>/dev/null; then
#     echo "[ERRO] Compilador C (gcc/cc) não encontrado. Ele é essencial para o JIT do Triton/PyTorch."
#     echo "Instale-o usando seu gerenciador de pacotes (ex: sudo apt install build-essential)."
#     exit 1
# fi

# ---- Valores Padrão ----

# Rede
HOST="localhost"
PORT=9500

# Sessão
SESSION_NAME="fl_puma"

# Treinamento
CLIENT_COUNT=2
ROUNDS=5
ROUND_TIMEOUT_FLAG=
DATASET="MNIST"
DATASET_CLIENTS=""
SKIP_DATASET=0
BATCH_SIZE=32
CUSTOM_BATCH_SIZE=0
MAX_CLIENTS=25
SIMULATIONS=1
START_RUN=1
EXP_NAME_OVERRIDE=""
AUTO_NEXT=0

# Modelo
MODEL="cnn"
STRATEGY="lora"
RANK=8
CONFIG_FILE=""

# Dispositivo
DEVICE="cuda"
DEVICE_ID="0"
CUSTOM_DID=0
USE_CPU=0

# Pruning
PRUNE=1
PRUNE_FREQ=0
SORA_PRUNE=0
SORA_THRESHOLD=""
MIN_RANK=""

# ALA
ALA=1

# Arquitetura (CNN)
IN_FEATURES=3
DIM=1600
NUM_CLASSES=10
CUSTOM_NUM_CLASSES=0
TEST_CLIENT_IDX=0

# PaCA
PACA=12
CUSTOM_PACA=0
ADAPTIVE_PACA=0
NO_LAYER_QUORUM=0
LAYER_AGG_MODE=""
RANDOM_PACA=0
PACA_MIN=1
PACA_MAX=12
CUSTOM_PACA_MAX=0
PACA_LIST=""
ADAPTIVE_PACA_MIN=""
ADAPTIVE_PACA_COOLDOWN=""
ANNEALING_RATIO=""

# Progressive Layer Dropping (PLD)
PLD=0
PLD_THETA=0.5
PLD_MODE="round"
PLD_DIRECTION="top_drop"
PLD_DECAY=5.0

# Rank Adaptativo
ADAPTIVE_RANK=0
ADAPTIVE_RANK_MIN=2
ADAPTIVE_RANK_MAX=8

# Persistência de Modelo
WEIGHTS_DIR="saved_weights"
SAVE_MODEL_FLAG=""
LOAD_MODEL_FLAG=""

# Otimização de Avaliação
SKIP_POST_EVAL=0
SKIP_TRAIN_EVAL=0

# Delta Coding (LHDQ)
DELTA_CODING=0

# QLoRA (backbone 4-bit NF4 + adaptadores LoRA 16 bits)
QLORA=0

# Simulação de Straggler (Cliente Lento)
STRAGGLER_IDX=-1
STRAGGLER_DELAY=0.0
STRAGGLER_ROUND=2

# ---- Função de Ajuda ----
show_help() {
    cat << 'EOF'
Uso: ./run.sh [opções]

Opções de Rede:
  -h, --host <host>           Host do servidor (padrão: localhost)
  -p, --port <port>           Porta do servidor (padrão: 9500)

Opções de Sessão:
  -s, --session <nome>        Nome da sessão tmux (padrão: fl_puma)
  --auto-next                 Não pausar entre simulações

Opções de Treinamento:
  -c, --clients <n>           Número de clientes (padrão: 2)
  -r, --rounds <n>            Número de rodadas (padrão: 5)
  --timeout <segundos>        Prazo fixo de coleta por rodada
  -d, --dataset <nome>        Dataset: Nome do dataset (deve existir um generate_Nome.py) (padrão: MNIST)
  --dataset-clients <n>       Número de clientes para gerar/validar o dataset (padrão: --clients)
  --skip-dataset              Pular geração/validação do dataset (usa os arquivos já existentes)
  --batch-size <n>            Tamanho do batch (padrão: 32)
  --max-clients <n>           Máximo de clientes permitidos (padrão: 22)
  --simulations <n>           Número de simulações (padrão: 1)
  --start-run <n>             Índice da primeira simulação (padrão: 1)
  --exp-name <nome>           Nome customizado do experimento

Opções de Modelo:
  -m, --model <tipo>          Modelo: cnn, clip, slm, lfm ou d1 (padrão: cnn)
  --strategy <tipo>           Estratégia: lora, sora_with_schedule, etc. (padrão: lora)
  --rank <n>                  Rank do LoRA/SoRA (padrão: 8)
  --config <path>             Caminho do YAML de config (ex: lora_clip/train_config.yml)

Opções de Dispositivo:
  --device <tipo>             Dispositivo: cuda, cpu, mps (padrão: auto-detectado)
  -did, --device-id <id>      ID da GPU (padrão: 0)
  --cpu                       Forçar uso de CPU

Opções de Pruning:
  --prune <0|1>               Habilitar pruning (padrão: 1)
  --prune-freq <n>            Frequência de pruning (padrão: 0; com --sora-prune sem --prune-freq usa metade das rodadas)
  --sora-prune                Habilitar pruning SoRA
  --sora-threshold <v>        Limiar |gate| <= v para poda SoRA (padrão servidor: 1e-4)
  --min-rank <n>              Rank mínimo por módulo na poda SoRA (padrão servidor: 2)

Opções de ALA:
  --ala <0|1>                 0=FedALA, 1=FedAvg (padrão: 1)

Opções de Arquitetura (CNN):
  --in-features <n>           Canais de entrada (padrão: 3)
  --dim <n>                   Dimensão intermediária (padrão: 1600)
  --num-classes <n>           Número de classes (padrão: 10)
  -t, --test-client-idx <n>   Índice do cliente de teste (padrão: 0)

Opções de PaCA:
  --paca <n>                  Valor fixo de PaCA (padrão: 12)
  --adaptive-paca             Habilitar PaCA adaptativo no servidor
  --no-layer-quorum           Desativar quórum de agregação por camada do PaCA
  --layer-agg-mode <modo>     Agregação heterogênea por camada: anchored, quorum ou none
  --random-paca               PaCA aleatório por cliente (entre --paca-min e --paca-max)
  --paca-min <n>              PaCA mínimo para modo aleatório (padrão: 1)
  --paca-max <n>              PaCA máximo para modo aleatório (padrão: 12)
  --paca-list <lista>         Lista de PaCA por cliente (ex: "4,8,12")

Opções de Progressive Layer Dropping (PLD):
  --pld                       Habilitar Progressive Layer Dropping (Zhang & He, NeurIPS 2020)
  --pld-theta <valor>         Taxa limite de retenção θ_bar ∈ (0, 1] (padrão: 0.5)
  --pld-mode <round|batch>    Granularidade do sorteio PLD (padrão: round)
  --pld-direction <dir>       Direção por profundidade: top_drop, bottom_drop ou uniform (padrão: top_drop)
  --pld-decay <valor>         Constante de decaimento temporal γ_pld = decay / rounds (padrão: 5.0)

Opções de Rank Adaptativo:
  --adaptive-rank             Habilitar rank adaptativo no servidor
  --adaptive-rank-min <n>     Rank mínimo no rank adaptativo (padrão: 2)
  --adaptive-rank-max <n>     Rank máximo no rank adaptativo (padrão: 8)

Persistência de Modelo:
  --save [path]               Salvar modelo (path opcional, gera nome automático)
  --load [path]               Carregar modelo (path opcional, gera nome automático)

Otimização de Avaliação:
  --skip-post-eval            Pular todas as avaliações pós-treino (mantém apenas Global Model Test Acc)
  --skip-train-eval           Pular apenas a avaliação no conjunto de treino pós-treino

Compressão:
  --delta-coding              Ativa LHDQ (Low Huffman-coded Delta Quantization) em vez de int8

QLoRA:
  --qlora                     Backbone 4-bit NF4 + DoubleQuant, adaptadores LoRA/SoRA 16 bits
                              (requer --model slm|lfm|d1 --strategy lora|sora_with_schedule|sora_no_schedule; suporta INT8 e LHDQ)

Outros:
  --help                      Exibir esta mensagem
EOF
    exit 0
}

# ---- Processamento de Argumentos ----
while [ $# -gt 0 ]; do
    case $1 in
        --help) show_help ;;

        # Rede
        -h|--host) HOST="$2"; shift 2 ;;
        -p|--port) PORT="$2"; shift 2 ;;

        # Sessão
        -s|--session) SESSION_NAME="$2"; shift 2 ;;
        --auto-next) AUTO_NEXT=1; shift 1 ;;

        # Treinamento
        -c|--clients) CLIENT_COUNT="$2"; shift 2 ;;
        -r|--rounds) ROUNDS="$2"; shift 2 ;;
        --timeout)
            if [[ ! ${2-} =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$ ]]; then
                echo "[ERRO] Informe --timeout em segundos." >&2
                exit 1
            fi
            ROUND_TIMEOUT_FLAG="--timeout $2"
            shift 2
            ;;
        -d|--dataset) DATASET="$2"; shift 2 ;;
        --dataset-clients) DATASET_CLIENTS="$2"; shift 2 ;;
        --skip-dataset) SKIP_DATASET=1; shift 1 ;;
        --batch-size) BATCH_SIZE="$2"; CUSTOM_BATCH_SIZE=1; shift 2 ;;
        --max-clients) MAX_CLIENTS="$2"; shift 2 ;;
        --simulations) SIMULATIONS="$2"; shift 2 ;;
        --start-run) START_RUN="$2"; shift 2 ;;
        --exp-name) EXP_NAME_OVERRIDE="$2"; shift 2 ;;

        # Modelo
        -m|--model) MODEL="$2"; shift 2 ;;
        --strategy) STRATEGY="$2"; shift 2 ;;
        --rank) RANK="$2"; shift 2 ;;
        --config) CONFIG_FILE="$2"; shift 2 ;;

        # Dispositivo
        --device)
            DEVICE="$2"
            if [[ "$DEVICE" =~ ^cuda:([0-9]+)$ ]]; then
                DEVICE_ID="${BASH_REMATCH[1]}"
                CUSTOM_DID=1
                DEVICE="cuda"
            fi
            shift 2
            ;;
        -did|--device-id|-g|--gpu) DEVICE_ID="$2"; CUSTOM_DID=1; shift 2 ;;
        --cpu) USE_CPU=1; shift 1 ;;

        # Pruning
        --prune) PRUNE="$2"; shift 2 ;;
        --prune-freq) PRUNE_FREQ="$2"; shift 2 ;;
        --sora-prune) SORA_PRUNE=1; shift 1 ;;
        --sora-threshold) SORA_THRESHOLD="$2"; shift 2 ;;
        --min-rank) MIN_RANK="$2"; shift 2 ;;

        # ALA
        --ala) ALA="$2"; shift 2 ;;

        # Arquitetura (CNN)
        --in-features) IN_FEATURES="$2"; shift 2 ;;
        --dim) DIM="$2"; shift 2 ;;
        --num-classes) NUM_CLASSES="$2"; CUSTOM_NUM_CLASSES=1; shift 2 ;;
        -t|--test-client-idx) TEST_CLIENT_IDX="$2"; shift 2 ;;

        # PaCA
        --paca) PACA="$2"; CUSTOM_PACA=1; shift 2 ;;
        --adaptive-paca) ADAPTIVE_PACA=1; shift 1 ;;
        --no-layer-quorum) NO_LAYER_QUORUM=1; shift 1 ;;
        --layer-agg-mode) LAYER_AGG_MODE="$2"; shift 2 ;;
        --adaptive-paca-min) ADAPTIVE_PACA_MIN="$2"; shift 2 ;;
        --adaptive-paca-cooldown) ADAPTIVE_PACA_COOLDOWN="$2"; shift 2 ;;
        --annealing-ratio) ANNEALING_RATIO="$2"; shift 2 ;;
        --random-paca) RANDOM_PACA=1; shift 1 ;;
        --paca-min) PACA_MIN="$2"; shift 2 ;;
        --paca-max) PACA_MAX="$2"; CUSTOM_PACA_MAX=1; shift 2 ;;
        --paca-list) PACA_LIST="$2"; shift 2 ;;

        # Progressive Layer Dropping (PLD)
        --pld) PLD=1; shift 1 ;;
        --pld-theta) PLD_THETA="$2"; shift 2 ;;
        --pld-mode) PLD_MODE="$2"; shift 2 ;;
        --pld-direction) PLD_DIRECTION="$2"; shift 2 ;;
        --pld-decay) PLD_DECAY="$2"; shift 2 ;;

        # Rank Adaptativo
        --adaptive-rank) ADAPTIVE_RANK=1; shift 1 ;;
        --adaptive-rank-min) ADAPTIVE_RANK_MIN="$2"; shift 2 ;;
        --adaptive-rank-max) ADAPTIVE_RANK_MAX="$2"; shift 2 ;;
        --allow-rank-upscale) ALLOW_RANK_UPSCALE=1; shift 1 ;;

        # Persistência de Modelo
        --save)
            if [[ ! $2 =~ ^- ]] && [[ -n $2 ]]; then
                SAVE_MODEL_PATH="$2"; shift 2
            else
                SAVE_MODEL_PATH="$WEIGHTS_DIR/${MODEL}_${STRATEGY}_rank${RANK}_prune${PRUNE}_freq${PRUNE_FREQ}_${DATASET}.pt"; shift 1
            fi
            SAVE_MODEL_FLAG="--save-model $SAVE_MODEL_PATH"
            ;;
        --load)
            if [[ ! $2 =~ ^- ]] && [[ -n $2 ]]; then
                LOAD_MODEL_PATH="$2"; shift 2
            else
                LOAD_MODEL_PATH="$WEIGHTS_DIR/${MODEL}_${STRATEGY}_rank${RANK}_prune${PRUNE}_freq${PRUNE_FREQ}_${DATASET}.pt"; shift 1
            fi
            LOAD_MODEL_FLAG="--load-model $LOAD_MODEL_PATH"
            ;;

        # Otimização de Avaliação
        --skip-post-eval) SKIP_POST_EVAL=1; shift 1 ;;
        --skip-train-eval) SKIP_TRAIN_EVAL=1; shift 1 ;;

        # Delta Coding (LHDQ)
        --delta-coding) DELTA_CODING=1; shift 1 ;;

        # QLoRA
        --qlora) QLORA=1; shift 1 ;;

        # Straggler
        --straggler-idx) STRAGGLER_IDX="$2"; shift 2 ;;
        --straggler-delay) STRAGGLER_DELAY="$2"; shift 2 ;;
        --straggler-round) STRAGGLER_ROUND="$2"; shift 2 ;;

        *) echo "❌ Argumento desconhecido: $1"; exit 1 ;;
    esac
done

# ---- Auto-inferência de NUM_CLASSES por Dataset ----
if [ "$CUSTOM_NUM_CLASSES" -eq 0 ]; then
    case "$DATASET" in
        Banking77)       NUM_CLASSES=77 ;;
        CFColor|cfcolor) NUM_CLASSES=2 ;;
        ChessBench)      NUM_CLASSES=128 ;;
        OxfordPets)      NUM_CLASSES=37 ;;
        DTD)             NUM_CLASSES=47 ;;
        FGVCAircraft)    NUM_CLASSES=100 ;;
        Flowers102)      NUM_CLASSES=102 ;;
        Cifar100)        NUM_CLASSES=100 ;;
        Cifar10|MNIST)   NUM_CLASSES=10 ;;
    esac
fi

# ---- Auto-detecção de Dispositivo (GPU / MPS / CPU) ----
NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l)
MPS_AVAILABLE=0
if [ "$(uname)" = "Darwin" ]; then
    if command -v python >/dev/null 2>&1; then
        PYTHON_CMD=python
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_CMD=python3
    fi
    if [ -n "$PYTHON_CMD" ]; then
        MPS_AVAILABLE=$($PYTHON_CMD -c 'import torch, sys
print(int(getattr(torch.backends.mps, "is_available", lambda: False)()))' 2>/dev/null || echo 0)
    fi
fi
MPS_AVAILABLE=${MPS_AVAILABLE:-0}

if [ "$USE_CPU" -eq 1 ]; then
    DEVICE="cpu"
    NUM_GPUS=0
elif [ "$DEVICE" = "mps" ] && [ "$MPS_AVAILABLE" -eq 1 ]; then
    NUM_GPUS=0
elif [ "$NUM_GPUS" -eq 0 ]; then
    if [ "$MPS_AVAILABLE" -eq 1 ]; then
        DEVICE="mps"
    else
        DEVICE="cpu"
    fi
else
    DEVICE="cuda"
fi

# ---- Validação ----
if [ "$MODEL" = "clip" ] || [ "$MODEL" = "slm" ] || [ "$MODEL" = "lfm" ] || [ "$MODEL" = "d1" ]; then
    if [ -z "$CONFIG_FILE" ]; then
        if [ "$MODEL" = "d1" ]; then
            CONFIG_FILE="lora_d1/train_config.yml"
        elif [ "$MODEL" = "lfm" ]; then
            CONFIG_FILE="lora_lfm/train_config.yml"
        elif [ "$MODEL" = "slm" ]; then
            CONFIG_FILE="lora_slm/train_config.yml"
        elif [ "$MODEL" = "clip" ]; then
            CONFIG_FILE="lora_clip/train_config.yml"
        fi
    fi
    
    # Auto-ajuste de PaCA conforme o modelo (SLM=28, LFM/d1=24, CLIP=12)
    if [ "$CUSTOM_PACA" -eq 0 ]; then
        if [ "$MODEL" = "lfm" ] || [ "$MODEL" = "d1" ]; then
            PACA=24
        elif [ "$MODEL" = "slm" ]; then
            PACA=28
        elif [ "$MODEL" = "clip" ]; then
            PACA=12
        fi
    fi
    if [ "$CUSTOM_PACA_MAX" -eq 0 ]; then
        if [ "$MODEL" = "lfm" ] || [ "$MODEL" = "d1" ]; then
            PACA_MAX=24
        elif [ "$MODEL" = "slm" ]; then
            PACA_MAX=28
        elif [ "$MODEL" = "clip" ]; then
            PACA_MAX=12
        fi
    fi

    # Batch size padrão reduzido para Foundation Models (SLM/LFM/d1) se não especificado pelo usuário
    if [ "$CUSTOM_BATCH_SIZE" -eq 0 ]; then
        if [ "$MODEL" = "lfm" ] || [ "$MODEL" = "slm" ] || [ "$MODEL" = "d1" ]; then
            BATCH_SIZE=4
        fi
    fi
fi

if [ "$QLORA" -eq 1 ]; then
    if [ "$MODEL" = "slm" ] || [ "$MODEL" = "lfm" ] || [ "$MODEL" = "d1" ]; then
        if [ "$STRATEGY" != "lora" ] && [ "$STRATEGY" != "sora_with_schedule" ] && [ "$STRATEGY" != "sora_no_schedule" ]; then
            echo "❌ [ERRO] --qlora com --model $MODEL requer --strategy lora|sora_with_schedule|sora_no_schedule (atual: $STRATEGY)"
            exit 1
        fi
    else
        echo "❌ [ERRO] --qlora requer --model slm|lfm|d1 (atual: model=$MODEL, strategy=$STRATEGY)"
        exit 1
    fi
fi

# ---- Exibição da Configuração ----
echo "===================================="
echo "[INFO] Configuração do Treinamento FL:"
echo "===================================="
echo "  Clientes: $CLIENT_COUNT | Rodadas: $ROUNDS | Simulações: $SIMULATIONS"
echo "  Dataset: $DATASET | Prune: $PRUNE"
echo "  ALA (0=FedALA, 1=FedAvg): $ALA"
if [ "$MODEL" = "clip" ]; then
    echo "  Modelo: CLIP | Estratégia: $STRATEGY | Config: $CONFIG_FILE"
elif [ "$MODEL" = "slm" ]; then
    echo "  Modelo: SLM (Qwen-VL) | Estratégia: $STRATEGY | Config: $CONFIG_FILE"
elif [ "$MODEL" = "lfm" ]; then
    echo "  Modelo: LFM (DecisionLFM LiquidAI) | Estratégia: $STRATEGY | Config: $CONFIG_FILE"
elif [ "$MODEL" = "d1" ]; then
    echo "  Modelo: d1-2B (LiquidAI Decision System One) | Estratégia: $STRATEGY | Config: $CONFIG_FILE"
else
    echo "  Modelo: CNN Simples Padrão"
fi
if [ "$CUSTOM_DID" -eq 1 ]; then
    echo "  Device: $DEVICE (GPU $DEVICE_ID EXCLUSIVA para Servidor e todos os Clientes) | Sessão TMUX: $SESSION_NAME"
else
    echo "  Device: $DEVICE (Round-Robin entre $NUM_GPUS GPUs detectadas) | Sessão TMUX: $SESSION_NAME"
fi

if [ "$RANDOM_PACA" -eq 1 ]; then
    echo "  PaCA Heterogêneo: ATIVADO (aleatório entre $PACA_MIN e $PACA_MAX)"
elif [ -n "$PACA_LIST" ]; then
    echo "  PaCA Heterogêneo: ATIVADO (lista: $PACA_LIST)"
else
    if [ "$ADAPTIVE_PACA" -eq 1 ]; then
        echo "  PaCA: $PACA (MÁXIMO) | PaCA Adaptativo (Server): ATIVADO"
    else
        echo "  PaCA: $PACA (fixo para todos)"
    fi
fi

if [ "$ADAPTIVE_RANK" -eq 1 ]; then
    echo "  Rank Adaptativo:    ATIVADO (min: $ADAPTIVE_RANK_MIN, max: $ADAPTIVE_RANK_MAX)"
fi
if [ "$PLD" -eq 1 ]; then
    if [ "$ADAPTIVE_PACA" -eq 1 ]; then
        echo "  PLD (PUMA-PLD):     ATIVADO (mode=$PLD_MODE, dir=$PLD_DIRECTION, θ_bar=$PLD_THETA na janela PaCA adaptativa, decay=$PLD_DECAY)"
    else
        echo "  PLD:                ATIVADO (mode=$PLD_MODE, dir=$PLD_DIRECTION, θ_bar=$PLD_THETA, decay=$PLD_DECAY)"
    fi
fi

if [ -n "$SAVE_MODEL_FLAG" ]; then echo "  Salvar modelo: SIM ($SAVE_MODEL_PATH)"; fi
if [ -n "$LOAD_MODEL_FLAG" ]; then echo "  Carregar modelo: SIM ($LOAD_MODEL_PATH)"; fi
if [ "$DELTA_CODING" -eq 1 ]; then echo "  Compressão: LHDQ (Delta Coding ~1.67 bits/param)"; else echo "  Compressão: INT8 padrão (8 bits/param)"; fi
if [ "$QLORA" -eq 1 ]; then echo "  QLoRA:              ATIVADO (NF4 + DoubleQuant, LoRA bf16, AdamW + clip 1.0)"; fi
echo "===================================="

# ---- Preparação do Dataset ----
if [ "$SKIP_DATASET" -eq 1 ]; then
    echo "[INFO] --skip-dataset ativado: pulando geração/validação de '$DATASET'."
else
    DATASET_CLIENT_TARGET="${DATASET_CLIENTS:-$CLIENT_COUNT}"
    # Busca o script no diretório dataset
    SCRIPT_PATH=$(find ../dataset -maxdepth 1 -iname "generate_${DATASET}.py" -print -quit)
    if [ -n "$SCRIPT_PATH" ]; then
        if [ "$DATASET" = "MNIST" ]; then
            uv run --no-sync "$SCRIPT_PATH" noniid - dir --num-clients "$DATASET_CLIENT_TARGET"
        else
            uv run --no-sync "$SCRIPT_PATH" noniid - dir "$DATASET_CLIENT_TARGET"
        fi
    else
        echo "[ERRO] Dataset não reconhecido ou script de geração não encontrado para: $DATASET"
        exit 1
    fi
fi

if [ -n "$SAVE_MODEL_FLAG" ]; then
    mkdir -p "$WEIGHTS_DIR"
fi

# ---- Nome do Experimento ----
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
if [ -n "$EXP_NAME_OVERRIDE" ]; then
    EXP_NAME="$EXP_NAME_OVERRIDE"
else
    if [ "$ADAPTIVE_PACA" -eq 1 ] && [ "$ADAPTIVE_RANK" -eq 1 ]; then
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_adaptpaca_adaptrank"
    elif [ "$ADAPTIVE_PACA" -eq 1 ]; then
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_adaptpaca"
    elif [ "$ADAPTIVE_RANK" -eq 1 ]; then
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_adaptrank"
    elif [ "$RANDOM_PACA" -eq 1 ]; then
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_randompaca"
    elif [ -n "$PACA_LIST" ]; then
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_pacalist"
    else
        EXP_NAME="${SESSION_NAME}_${DATASET}_${MODEL}_${STRATEGY}_prune${PRUNE}_ala${ALA}_paca${PACA}"
    fi
    # Sufixo PLD
    if [ "$PLD" -eq 1 ]; then
        EXP_NAME="${EXP_NAME}_pld"
    fi
    # Sufixo de compressão LHDQ
    if [ "$DELTA_CODING" -eq 1 ]; then
        EXP_NAME="${EXP_NAME}_deltacoding"
    fi
    # Sufixo QLoRA
    if [ "$QLORA" -eq 1 ]; then
        EXP_NAME="${EXP_NAME}_qlora"
    fi
fi
echo "[INFO] Diretório de Resultados: ../results/$EXP_NAME"

# ---- Loop de Simulações ----
END_RUN=$((START_RUN + SIMULATIONS - 1))
for RUN in $(seq $START_RUN $END_RUN); do
    echo "========================================================="
    echo "[INFO] INICIANDO SIMULAÇÃO $RUN DE $SIMULATIONS"
    echo "========================================================="

    # PaCA do servidor: se heterogêneo, usar o máximo
    if [ "$RANDOM_PACA" -eq 1 ]; then
        SERVER_PACA=$PACA_MAX
    elif [ -n "$PACA_LIST" ]; then
        SERVER_PACA=$(echo "$PACA_LIST" | tr ',' '\n' | sort -rn | head -1)
    else
        SERVER_PACA=$PACA
    fi

    # Diretório de logs
    LOG_DIR="../results/$EXP_NAME/logs/sim_$RUN"
    mkdir -p "$LOG_DIR"

    # Comando do servidor
    SERVER_CMD="OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=$DEVICE_ID uv run --no-sync server.py \
        --host $HOST \
        --port $PORT \
        --clients-per-round $CLIENT_COUNT \
        --rounds $ROUNDS \
        $ROUND_TIMEOUT_FLAG \
        --dataset $DATASET \
        --test-client-idx $TEST_CLIENT_IDX \
        --in-features $IN_FEATURES \
        --num-classes $NUM_CLASSES \
        --dim $DIM \
        --batch-size $BATCH_SIZE \
        --max-clients $MAX_CLIENTS \
        --prune $PRUNE \
        --device $DEVICE \
        -did $DEVICE_ID \
        --model $MODEL \
        --strategy $STRATEGY \
        --rank $RANK \
        --paca $SERVER_PACA \
        --config \"$CONFIG_FILE\" \
        --prune-freq $PRUNE_FREQ \
        $SAVE_MODEL_FLAG \
        $LOAD_MODEL_FLAG \
        --run-id $RUN \
        --exp-name $EXP_NAME \
        --timestamp $TIMESTAMP"
    if [ "$ADAPTIVE_PACA" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --adaptive-paca"
        if [ -n "$ADAPTIVE_PACA_MIN" ]; then
            SERVER_CMD="$SERVER_CMD --adaptive-paca-min $ADAPTIVE_PACA_MIN"
        fi
        if [ -n "$ADAPTIVE_PACA_COOLDOWN" ]; then
            SERVER_CMD="$SERVER_CMD --adaptive-paca-cooldown $ADAPTIVE_PACA_COOLDOWN"
        fi
    fi
    if [ "$NO_LAYER_QUORUM" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --no-layer-quorum"
    fi
    if [ -n "$LAYER_AGG_MODE" ]; then
        SERVER_CMD="$SERVER_CMD --layer-agg-mode $LAYER_AGG_MODE"
    fi
    if [ -n "$ANNEALING_RATIO" ]; then
        SERVER_CMD="$SERVER_CMD --annealing-ratio $ANNEALING_RATIO"
    fi
    if [ "$ADAPTIVE_RANK" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --adaptive-rank --adaptive-rank-min $ADAPTIVE_RANK_MIN --adaptive-rank-max $ADAPTIVE_RANK_MAX"
    fi
    if [ "${ALLOW_RANK_UPSCALE:-0}" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --allow-rank-upscale"
    fi
    if [ "$SORA_PRUNE" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --sora-prune"
    fi
    if [ -n "$SORA_THRESHOLD" ]; then
        SERVER_CMD="$SERVER_CMD --sora-threshold $SORA_THRESHOLD"
    fi
    if [ -n "$MIN_RANK" ]; then
        SERVER_CMD="$SERVER_CMD --min-rank $MIN_RANK"
    fi
    if [ "$DELTA_CODING" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --delta-coding"
    fi
    if [ "$QLORA" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --qlora"
    fi
    if [ "$PLD" -eq 1 ]; then
        SERVER_CMD="$SERVER_CMD --pld --pld-theta $PLD_THETA --pld-mode $PLD_MODE --pld-direction $PLD_DIRECTION --pld-decay $PLD_DECAY"
    fi
    SERVER_CMD="$SERVER_CMD 2>&1 | tee $LOG_DIR/server.log"

    if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
        echo "[AVISO] Sessão tmux '$SESSION_NAME' anterior encontrada. Encerrando sessão antiga antes de iniciar..."
        tmux kill-session -t "$SESSION_NAME" 2>/dev/null || true
        sleep 1
    fi

    if [ "$AUTO_NEXT" -eq 1 ]; then
        tmux new-session -d -s "$SESSION_NAME" "$SERVER_CMD"
    else
        tmux new-session -d -s "$SESSION_NAME" "$SERVER_CMD ; echo 'Pressione ENTER nesta tela do servidor para fechar a sessão do tmux...'; read; tmux kill-session -t $SESSION_NAME"
    fi
    sleep 2

    # Lançar clientes
    for i in $(seq 0 $((CLIENT_COUNT-1))); do
        # Flags de PaCA para o cliente
        PACA_FLAGS="--paca $PACA"
        if [ "$RANDOM_PACA" -eq 1 ]; then
            PACA_FLAGS="--random-paca --paca-min $PACA_MIN --paca-max $PACA_MAX"
        elif [ -n "$PACA_LIST" ]; then
            PACA_FLAGS="--paca-list $PACA_LIST"
        fi

        # Flags de Otimização de Avaliação
        EVAL_FLAGS=""
        if [ "$SKIP_POST_EVAL" -eq 1 ]; then
            EVAL_FLAGS="$EVAL_FLAGS --skip-post-eval"
        fi
        if [ "$SKIP_TRAIN_EVAL" -eq 1 ]; then
            EVAL_FLAGS="$EVAL_FLAGS --skip-train-eval"
        fi

        # Distribuição round-robin de GPUs
        if [ "$CUSTOM_DID" -eq 1 ]; then
            CLIENT_DEVICE_ID=$DEVICE_ID
        elif [ "$NUM_GPUS" -gt 0 ]; then
            CLIENT_DEVICE_ID=$((i % NUM_GPUS))
        else
            CLIENT_DEVICE_ID="0"
        fi

        CLIENT_CMD="OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=$CLIENT_DEVICE_ID uv run --no-sync client.py \
            --client-idx $i \
            --host $HOST \
            --port $PORT \
            --dataset $DATASET \
            --rounds $ROUNDS \
            --batch-size $BATCH_SIZE \
            --ala $ALA \
            --device $DEVICE \
            --device_id $CLIENT_DEVICE_ID \
            --model $MODEL \
            --strategy $STRATEGY \
            --rank $RANK \
            $PACA_FLAGS \
            $EVAL_FLAGS \
            --config \"$CONFIG_FILE\" \
            --num-classes $NUM_CLASSES \
            --in-features $IN_FEATURES \
            --run-id $RUN \
            --exp-name $EXP_NAME \
            --timestamp $TIMESTAMP"
        if [ "$DELTA_CODING" -eq 1 ]; then
            CLIENT_CMD="$CLIENT_CMD --delta-coding"
        fi
        if [ "$QLORA" -eq 1 ]; then
            CLIENT_CMD="$CLIENT_CMD --qlora"
        fi
        if [ "$ADAPTIVE_PACA" -eq 1 ]; then
            CLIENT_CMD="$CLIENT_CMD --adaptive-paca"
        fi
        if [ "$PLD" -eq 1 ]; then
            CLIENT_CMD="$CLIENT_CMD --pld --pld-theta $PLD_THETA --pld-mode $PLD_MODE --pld-direction $PLD_DIRECTION --pld-decay $PLD_DECAY"
        fi
        if [ "$STRAGGLER_IDX" -ge 0 ]; then
            CLIENT_CMD="$CLIENT_CMD --straggler-idx $STRAGGLER_IDX --straggler-delay $STRAGGLER_DELAY --straggler-round $STRAGGLER_ROUND"
        fi
        CLIENT_CMD="$CLIENT_CMD 2>&1 | tee $LOG_DIR/client_$i.log"
        if [ "$AUTO_NEXT" -eq 0 ]; then
            CLIENT_CMD="$CLIENT_CMD ; read"
        fi
        tmux new-window -t "$SESSION_NAME" -n "Client-$i" "$CLIENT_CMD"
    done

    echo "[INFO] Aguardando a simulação $RUN terminar em segundo plano..."
    while tmux has-session -t "$SESSION_NAME" 2>/dev/null; do
        sleep 5
    done

    echo "[INFO] Simulação $RUN concluída com sucesso!"
    sleep 2
done