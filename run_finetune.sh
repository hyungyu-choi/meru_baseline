#!/bin/bash
# ==============================================================================
# Finetune MERU with LongCLIP positional interpolation
#
# Usage examples:
#
#   # Standard MERU finetuning (no polar loss)
#   bash run_finetune.sh \
#       --gpus 0 \
#       --model large \
#       --checkpoint checkpoints/meru_vit_l.pth \
#       --json-path /data/captions.json \
#       --image-dir /data/images
#
#   # With polar decomposition losses
#   bash run_finetune.sh \
#       --gpus 0,1 \
#       --model large \
#       --checkpoint checkpoints/meru_vit_l.pth \
#       --json-path /data/captions.json \
#       --image-dir /data/images \
#       --polar
#
#   # Polar-only (no original contrastive/entailment)
#   bash run_finetune.sh \
#       --gpus 0,1 \
#       --model large \
#       --checkpoint checkpoints/meru_vit_l.pth \
#       --json-path /data/captions.json \
#       --image-dir /data/images \
#       --polar-only
#
#   # Polar-only with custom weights
#   bash run_finetune.sh \
#       --gpus 0,1,2,3 \
#       --model large \
#       --checkpoint checkpoints/meru_vit_l.pth \
#       --json-path /data/captions.json \
#       --image-dir /data/images \
#       --polar \
#       --height-weight 0.2 \
#       --height-margin 0.1 \
#       --angular-weight 0.05
# ==============================================================================

set -e

# ------- Ensure we run from the project root ---------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ------- Defaults -------------------------------------------------------------
GPUS="3"
MODEL_SIZE="large"
CHECKPOINT=""
JSON_PATH="./meru/datasets/docci_train.json"
IMAGE_DIR="../vision-language/pipline/dataset/images"
OUTPUT_DIR=""
RESUME=""
POLAR=""
POLAR_ONLY=""
HEIGHT_WEIGHT=1
HEIGHT_MARGIN=0.5
ANGULAR_WEIGHT=1
LOG_PERIOD=50
CHECKPOINT_PERIOD=2000
NUM_MACHINES=1
MACHINE_RANK=0
DIST_URL="tcp://127.0.0.1:$(shuf -i 10000-19999 -n 1)"
OVERRIDES=()

# ------- Parse command line ---------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpus)
            GPUS="$2"
            shift 2
            ;;
        --model)
            MODEL_SIZE="$2"
            shift 2
            ;;
        --checkpoint)
            CHECKPOINT="$2"
            shift 2
            ;;
        --json-path)
            JSON_PATH="$2"
            shift 2
            ;;
        --image-dir)
            IMAGE_DIR="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --resume)
            RESUME="--resume"
            shift
            ;;
        --polar)
            POLAR="--polar"
            shift
            ;;
        --polar-only)
            POLAR_ONLY="--polar-only"
            shift
            ;;
        --height-weight)
            HEIGHT_WEIGHT="$2"
            shift 2
            ;;
        --height-margin)
            HEIGHT_MARGIN="$2"
            shift 2
            ;;
        --angular-weight)
            ANGULAR_WEIGHT="$2"
            shift 2
            ;;
        --log-period)
            LOG_PERIOD="$2"
            shift 2
            ;;
        --checkpoint-period)
            CHECKPOINT_PERIOD="$2"
            shift 2
            ;;
        --dist-url)
            DIST_URL="$2"
            shift 2
            ;;
        *)
            # Treat as config override (e.g. train.num_iterations=5000)
            OVERRIDES+=("$1")
            shift
            ;;
    esac
done

# ------- Map model size to configs -------------------------------------------
case "${MODEL_SIZE}" in
    small|s|vit_s)
        TRAIN_CONFIG="configs/train_meru_vit_s.py"
        DEFAULT_CKPT="checkpoints/meru_vit_s.pth"
        CKPT_URL="https://dl.fbaipublicfiles.com/meru/meru_vit_s.pth"
        ;;
    base|b|vit_b)
        TRAIN_CONFIG="configs/train_meru_vit_b.py"
        DEFAULT_CKPT="checkpoints/meru_vit_b.pth"
        CKPT_URL="https://dl.fbaipublicfiles.com/meru/meru_vit_b.pth"
        ;;
    large|l|vit_l)
        TRAIN_CONFIG="configs/train_meru_vit_l.py"
        DEFAULT_CKPT="checkpoints/meru_vit_l.pth"
        CKPT_URL="https://dl.fbaipublicfiles.com/meru/meru_vit_l.pth"
        ;;
    *)
        echo "ERROR: Unknown model size '${MODEL_SIZE}'."
        echo "  Choose from: small (s), base (b), large (l)"
        exit 1
        ;;
esac

FINETUNE_CONFIG="configs/finetune_meru_vit_l.py"

# Use default checkpoint if not specified.
if [ -z "${CHECKPOINT}" ]; then
    CHECKPOINT="${DEFAULT_CKPT}"
fi

# Default output dir includes model size.
if [ -z "${OUTPUT_DIR}" ]; then
    OUTPUT_DIR="./output/finetune_longclip_${MODEL_SIZE}_polar_only"
fi

# ------- Compute GPU count from comma-separated list -------------------------
# e.g. "0,2,3" -> NUM_GPUS=3
NUM_GPUS=$(echo "${GPUS}" | tr ',' '\n' | wc -l)

# Set CUDA_VISIBLE_DEVICES so torch only sees the requested GPUs.
export CUDA_VISIBLE_DEVICES="${GPUS}"

# ------- Sanity checks --------------------------------------------------------

if [ ! -f "${CHECKPOINT}" ]; then
    echo "ERROR: Pretrained checkpoint not found: ${CHECKPOINT}"
    echo ""
    echo "  Download with:"
    echo "    mkdir -p checkpoints"
    echo "    wget -O ${DEFAULT_CKPT} ${CKPT_URL}"
    exit 1
fi

if [ ! -f "${TRAIN_CONFIG}" ]; then
    echo "ERROR: Training config not found: ${TRAIN_CONFIG}"
    exit 1
fi

if [ ! -f "${FINETUNE_CONFIG}" ]; then
    echo "ERROR: Finetuning config not found: ${FINETUNE_CONFIG}"
    exit 1
fi

if [ -z "${JSON_PATH}" ]; then
    echo "ERROR: --json-path is required."
    echo "  Example: --json-path ../vision-language/GOAL/datasets/captions.json"
    exit 1
fi

if [ -z "${IMAGE_DIR}" ]; then
    echo "ERROR: --image-dir is required."
    echo "  Example: --image-dir ../vision-language/pipline/dataset/images"
    exit 1
fi

if [ ! -e "${JSON_PATH}" ]; then
    echo "ERROR: JSON path does not exist: ${JSON_PATH}"
    exit 1
fi

if [ ! -d "${IMAGE_DIR}" ]; then
    echo "ERROR: Image directory does not exist: ${IMAGE_DIR}"
    exit 1
fi

# ------- Print configuration -------------------------------------------------

echo "========================================================================"
echo "  MERU Finetuning with LongCLIP Positional Interpolation"
echo "========================================================================"
echo "  Model size            : ${MODEL_SIZE}"
echo "  Pretrained checkpoint : ${CHECKPOINT}"
echo "  Training config       : ${TRAIN_CONFIG}"
echo "  Finetuning config     : ${FINETUNE_CONFIG}"
echo "  JSON path             : ${JSON_PATH}"
echo "  Image directory       : ${IMAGE_DIR}"
echo "  Output directory      : ${OUTPUT_DIR}"
echo "  GPU IDs               : ${GPUS}"
echo "  Num GPUs              : ${NUM_GPUS}"
echo "  CUDA_VISIBLE_DEVICES  : ${CUDA_VISIBLE_DEVICES}"
if [ -n "${POLAR_ONLY}" ]; then
echo "  Polar loss            : POLAR-ONLY (no original contrastive/entailment)"
echo "    height_weight       : ${HEIGHT_WEIGHT}"
echo "    height_margin       : ${HEIGHT_MARGIN}"
echo "    angular_weight      : ${ANGULAR_WEIGHT}"
elif [ -n "${POLAR}" ]; then
echo "  Polar loss            : ENABLED (added to original losses)"
echo "    height_weight       : ${HEIGHT_WEIGHT}"
echo "    height_margin       : ${HEIGHT_MARGIN}"
echo "    angular_weight      : ${ANGULAR_WEIGHT}"
else
echo "  Polar loss            : disabled (standard MERU)"
fi
echo "  Config overrides      : ${OVERRIDES[*]:-none}"
echo "========================================================================"

# ------- Build polar loss arguments ------------------------------------------
POLAR_ARGS=""
if [ -n "${POLAR_ONLY}" ]; then
    POLAR_ARGS="--polar-only --height-weight ${HEIGHT_WEIGHT} --height-margin ${HEIGHT_MARGIN} --angular-weight ${ANGULAR_WEIGHT}"
elif [ -n "${POLAR}" ]; then
    POLAR_ARGS="--polar --height-weight ${HEIGHT_WEIGHT} --height-margin ${HEIGHT_MARGIN} --angular-weight ${ANGULAR_WEIGHT}"
fi

# ------- Run finetuning -------------------------------------------------------

python scripts/finetune.py \
    --config "${FINETUNE_CONFIG}" \
    --checkpoint-path "${CHECKPOINT}" \
    --train-config "${TRAIN_CONFIG}" \
    --json-path "${JSON_PATH}" \
    --image-dir "${IMAGE_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --num-gpus "${NUM_GPUS}" \
    --num-machines "${NUM_MACHINES}" \
    --machine-rank "${MACHINE_RANK}" \
    --dist-url "${DIST_URL}" \
    --log-period "${LOG_PERIOD}" \
    --checkpoint-period "${CHECKPOINT_PERIOD}" \
    ${RESUME:-} \
    ${POLAR_ARGS} \
    ${OVERRIDES[@]+"${OVERRIDES[@]}"}

echo ""
echo "========================================================================"
echo "  Finetuning complete!"
echo "  Checkpoints : ${OUTPUT_DIR}"
echo "  Logs        : tail -f ${OUTPUT_DIR}/log-rank0.txt"
echo "  Tensorboard : tensorboard --logdir ${OUTPUT_DIR}"
echo "========================================================================"