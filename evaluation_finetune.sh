#!/bin/bash
# ==============================================================================
# Evaluate a finetuned MERU model on retrieval tasks
#
# Usage examples:
#
#   # Evaluate on DOCCI with lorentz similarity
#   bash run_evaluate.sh \
#       --gpus 0 \
#       --model large \
#       --checkpoint output/finetune_longclip_large/checkpoint_final.pth \
#       --dataset docci
#
#   # Evaluate on COCO with cosine similarity
#   bash run_evaluate.sh \
#       --gpus 2 \
#       --model large \
#       --checkpoint output/finetune_longclip_large/checkpoint_final.pth \
#       --dataset coco \
#       --similarity cosine
#
#   # Evaluate on a custom JSON file
#   bash run_evaluate.sh \
#       --gpus 0 \
#       --model large \
#       --checkpoint output/finetune_longclip_large/checkpoint_final.pth \
#       --dataset-json /path/to/my_test.json
#
#   # Evaluate all datasets at once
#   for ds in docci coco flickr30k DCI; do
#       bash run_evaluate.sh --gpus 0 --model large \
#           --checkpoint output/checkpoint_final.pth --dataset $ds
#   done
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# ------- Defaults -------------------------------------------------------------
GPUS="0"
MODEL_SIZE="large"
CHECKPOINT="output/finetune_longclip_large/checkpoint_final.pth"
DATASET="docci"
DATASET_JSON=""
SIMILARITY="cosine"
CONTEXT_LENGTH=248
KEEP_LEN=20
BATCH_SIZE=32
NUM_WORKERS=4
IMAGE_SIZE=224

# ------- Parse command line ---------------------------------------------------
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpus)           GPUS="$2";           shift 2 ;;
        --model)          MODEL_SIZE="$2";     shift 2 ;;
        --checkpoint)     CHECKPOINT="$2";     shift 2 ;;
        --dataset)        DATASET="$2";        shift 2 ;;
        --dataset-json)   DATASET_JSON="$2";   shift 2 ;;
        --similarity)     SIMILARITY="$2";     shift 2 ;;
        --context-length) CONTEXT_LENGTH="$2"; shift 2 ;;
        --keep-len)       KEEP_LEN="$2";       shift 2 ;;
        --batch-size)     BATCH_SIZE="$2";     shift 2 ;;
        --num-workers)    NUM_WORKERS="$2";    shift 2 ;;
        --image-size)     IMAGE_SIZE="$2";     shift 2 ;;
        *)
            echo "ERROR: Unknown argument: $1"
            exit 1
            ;;
    esac
done

# ------- Sanity checks --------------------------------------------------------
if [ -z "${CHECKPOINT}" ]; then
    echo "ERROR: --checkpoint is required."
    exit 1
fi

if [ ! -f "${CHECKPOINT}" ]; then
    echo "ERROR: Checkpoint not found: ${CHECKPOINT}"
    exit 1
fi

# ------- Build dataset arg ----------------------------------------------------
DATASET_ARG="--dataset ${DATASET}"
if [ -n "${DATASET_JSON}" ]; then
    DATASET_ARG="--dataset-json ${DATASET_JSON}"
fi

# ------- Print configuration -------------------------------------------------
echo "========================================================================"
echo "  MERU Finetuned Model Evaluation"
echo "========================================================================"
echo "  Model size            : ${MODEL_SIZE}"
echo "  Checkpoint            : ${CHECKPOINT}"
if [ -n "${DATASET_JSON}" ]; then
echo "  Dataset JSON          : ${DATASET_JSON}"
else
echo "  Dataset               : ${DATASET}"
fi
echo "  Similarity            : ${SIMILARITY}"
echo "  Context length        : ${CONTEXT_LENGTH}"
echo "  GPU                   : ${GPUS}"
echo "  Batch size            : ${BATCH_SIZE}"
echo "========================================================================"

# ------- Run evaluation -------------------------------------------------------

python scripts/evaluate_finetune.py \
    ${DATASET_ARG} \
    --model "${MODEL_SIZE}" \
    --ckpt "${CHECKPOINT}" \
    --new-context-length "${CONTEXT_LENGTH}" \
    --keep-len "${KEEP_LEN}" \
    --similarity "${SIMILARITY}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --image-size "${IMAGE_SIZE}" \
    --gpus "${GPUS}"