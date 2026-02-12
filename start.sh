#!/bin/bash
set -e

# --- Default Configuration ---
VLLM_HOST="0.0.0.0"
VLLM_PORT=${VLLM_PORT:-8095}
VLLM_MODEL=${VLLM_MODEL:-"THUDM/GLM-4.1V-9B-Thinking"}
GPU_UTIL=${VLLM_GPU_MEMORY_UTILIZATION:-0.20}
API_KEY=${VLLM_API_KEY:-"local"}
ENABLE_MULTI_SEED=${ENABLE_MULTI_SEED_SELECTION:-true}

echo "-----------------------------------------------------"
echo "Configuration:"
echo "   ENABLE_MULTI_SEED_SELECTION: $ENABLE_MULTI_SEED"
echo "-----------------------------------------------------"

# Only start vLLM if multi-seed selection is enabled
if [ "$ENABLE_MULTI_SEED" = "true" ]; then
    echo "-----------------------------------------------------"
    echo "Starting vLLM Server (Isolated Env)"
    echo "   Model: $VLLM_MODEL"
    echo "   Port: $VLLM_PORT"
    echo "   GPU Util: $GPU_UTIL"
    echo "-----------------------------------------------------"

    # 1. Start vLLM in background
    /opt/vllm-env/bin/vllm serve "$VLLM_MODEL" \
        --revision "17193d2147da3acd0da358eb251ef862b47e7545" \
        --port "$VLLM_PORT" \
        --api-key "$API_KEY" \
        --max-model-len 8096 \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization $GPU_UTIL \
        --max_num_seqs 2 &

    # Save vLLM Process ID
    VLLM_PID=$!

    # 2. Wait for vLLM to be ready (Health Check)
    echo "Waiting for vLLM to become ready..."
    MAX_RETRIES=150
    COUNTER=0

    while [ $COUNTER -lt $MAX_RETRIES ]; do
        if curl -s -f "http://localhost:$VLLM_PORT/health" > /dev/null; then
            echo "vLLM is READY!"
            break
        fi

        echo "   ... loading model ($COUNTER/$MAX_RETRIES)"
        sleep 5
        let COUNTER=COUNTER+1
    done

    if [ $COUNTER -eq $MAX_RETRIES ]; then
        echo "vLLM failed to start within timeout."
        kill $VLLM_PID 2>/dev/null || true
        exit 1
    fi
else
    echo "-----------------------------------------------------"
    echo "Multi-seed selection DISABLED - skipping vLLM startup"
    echo "-----------------------------------------------------"
fi

echo "-----------------------------------------------------"
echo "Starting Main FastAPI Service"
echo "-----------------------------------------------------"

# 3. Start main app (Foreground)
exec python serve.py --port 10006
