#!/usr/bin/env bash
# run_gpu_tests.sh - GPU parity, smoke load, KLD-100, and speed benchmark runner for feat/stq-trellis.
#
# IMPORTANT: Stop any running Basalt / Strata container occupying the GPUs before running this script!
# Usage:
#   ./run_gpu_tests.sh parity        # Run GPU kernel & tier parity tests only (~30s)
#   ./run_gpu_tests.sh smoke         # Smoke-load Hot-173 pack + decode/prefill sanity (~2-3 min)
#   ./run_gpu_tests.sh kld           # Run basalt-bench --kld 100 against dsv41-bf16-base.kld
#   ./run_gpu_tests.sh speed         # Run basalt-bench -p 16384 -t conv,struct,prose
#   ./run_gpu_tests.sh all           # Run parity + kld + speed in order

set -euo pipefail

MODE="${1:-parity}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASALT_TEST_DIR="${BASALT_TEST_DIR:-/home/florian/ai-stack/basalt-test}"
MODEL_FILE="${MODEL_FILE:-${BASALT_TEST_DIR}/models/DeepSeek-V4.1-Flash-1017-STQ-Hot173-Loop.basalt}"
KLD_BASE="${KLD_BASE:-${BASALT_TEST_DIR}/data/kld-bases/dsv41-bf16-base.kld}"
IMAGE="${IMAGE:-strata3-base:proven}"
GPU_ORDER="${GPU_ORDER:-1,0}"

run_in_gpu_container() {
    docker run --rm --user "$(id -u):$(id -g)" \
        --ipc host --gpus all \
        --cap-add IPC_LOCK --cap-add SYS_RAWIO \
        --ulimit memlock=-1:-1 \
        -e CUDA_VISIBLE_DEVICES=0,1 \
        -e NVIDIA_VISIBLE_DEVICES=all \
        -v "${REPO_DIR}:/src" \
        -v "${BASALT_TEST_DIR}:/data" \
        -w /src \
        --entrypoint /bin/sh \
        "${IMAGE}" -c "$1"
}

run_parity() {
    echo "=== [1/3] exl3_gpu_parity (EXL3 + all 21 PAIR1 rates + mixed + clamped SwiGLU) ==="
    run_in_gpu_container './build/exl3_gpu_parity'
    echo "=== [2/3] ds41_prefill_ffn_parity ==="
    run_in_gpu_container './build/ds41_prefill_ffn_parity'
    echo "=== [3/3] expert_tier_test ==="
    run_in_gpu_container './build/expert_tier_test'
}

run_smoke() {
    local model_in_ctr="/data/models/$(basename "${MODEL_FILE}")"
    echo "=== Smoke load & short generation on ${MODEL_FILE} ==="
    run_in_gpu_container "
        ./bin/basalt generate \
            --model '${model_in_ctr}' \
            --gpu ${GPU_ORDER} --gpu-mode split \
            --kv fp8 --max-context 16384 --spec 8 \
            --vram-reserve-mib 256 --ram-reserve-mib 6144 \
            --seed 42 --temp 0 --max-tokens 64 \
            --prompt 'Explain in two concise sentences what a Hadamard transform does.'
    "
}

run_kld() {
    local model_in_ctr="/data/models/$(basename "${MODEL_FILE}")"
    local kld_in_ctr="/data/data/kld-bases/$(basename "${KLD_BASE}")"
    echo "=== basalt-bench --kld 100 on ${MODEL_FILE} ==="
    run_in_gpu_container "
        ./bin/basalt-bench \
            --engine /src/bin/basalt \
            --model '${model_in_ctr}' \
            --gpu ${GPU_ORDER} --gpu-mode split \
            --kld 100 --kld-base '${kld_in_ctr}' \
            -- --kv fp8 --vram-reserve-mib 256 --ram-reserve-mib 6144
    "
}

run_speed() {
    local model_in_ctr="/data/models/$(basename "${MODEL_FILE}")"
    echo "=== basalt-bench -p 16384 -t conv,struct,prose on ${MODEL_FILE} ==="
    run_in_gpu_container "
        ./bin/basalt-bench \
            --engine /src/bin/basalt \
            --model '${model_in_ctr}' \
            --gpu ${GPU_ORDER} --gpu-mode split \
            -p 16384 -t conv,struct,prose --seed 42 \
            -- --kv fp8 --spec 8 --draft-experts 64 --split-peer-fetch 0 \
               --vram-reserve-mib 256 --ram-reserve-mib 6144 \
               --pool-affinity auto --pool-workers 15
    "
}

case "${MODE}" in
    parity) run_parity ;;
    smoke)  run_smoke ;;
    kld)    run_kld ;;
    speed)  run_speed ;;
    all)
        run_parity
        run_kld
        run_speed
        ;;
    *)
        echo "Usage: $0 [parity|smoke|kld|speed|all]" >&2
        exit 2
        ;;
esac
