#!/bin/bash
# llama.cpp KV Cache Optimization Benchmark Script
# Run this script to benchmark different KV cache optimization configurations

set -e

# ============================================================================
# Configuration
# ============================================================================

# Model path - set via environment variable or modify here
MODEL="${MODEL:-}"

# Output directory
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
RESULTS_DIR="./benchmark-results-${TIMESTAMP}"
mkdir -p "$RESULTS_DIR"

# Benchmark parameters
N_PRED="${N_PRED:-4096}"           # Tokens to generate
N_CTX="${N_CTX:-32768}"            # Context size
N_THREADS="${N_THREADS:-$(nproc)}" # CPU threads
N_ITERATIONS="${N_ITERATIONS:-3}" # Iterations per config

# Prompt for testing (medium length ~120 tokens)
PROMPT="Once upon a time, in a land far away, there lived a brave knight who embarked on an epic journey to find the legendary treasure hidden within the mysterious depths of an ancient castle. The journey was filled with dangerous challenges, including dragons, traps, and dark forests that tested the knight's courage and determination at every turn."

# Binary path
BINARY="./build/bin/llama-cli"

# ============================================================================
# Functions
# ============================================================================

log() {
    echo "[$(date '+%H:%M:%S')] $*"
}

error() {
    echo "[$(date '+%H:%M:%S')] ERROR: $*" >&2
    exit 1
}

check_dependencies() {
    log "Checking dependencies..."

    if [ ! -f "$BINARY" ]; then
        error "Binary not found: $BINARY. Run 'cmake --build build --config Release' first."
    fi

    if [ -z "$MODEL" ]; then
        error "MODEL not set. Export MODEL=/path/to/model.gguf"
    fi

    if [ ! -f "$MODEL" ]; then
        error "Model file not found: $MODEL"
    fi

    # Check if jq is available for parsing (optional)
    if command -v jq >/dev/null 2>&1; then
        HAS_JQ=1
    else
        HAS_JQ=0
        log "Note: jq not found. Using basic text parsing."
    fi

    log "Dependencies OK. Binary: $BINARY, Model: $MODEL"
}

run_benchmark() {
    local config_name="$1"
    local extra_args="$2"
    local iteration="$3"

    local output_file="${RESULTS_DIR}/${config_name}_iter${iteration}.txt"
    local json_file="${RESULTS_DIR}/${config_name}_iter${iteration}.json"

    log "Running: $config_name (iteration $iteration/$N_ITERATIONS)"

    # Run llama-cli with timeout and capture output
    # We parse the output to extract metrics
    local start_time=$(date +%s.%N)

    $BINARY \
        -m "$MODEL" \
        -p "$PROMPT" \
        -n "$N_PRED" \
        -c "$N_CTX" \
        -t "$N_THREADS" \
        $extra_args \
        --seed 42 \
        --show-timings \
        --color off \
        -st \
        2>&1 | tee "$output_file"

    local end_time=$(date +%s.%N)
    local total_time=$(awk "BEGIN {print $end_time - $start_time}")

    # Parse metrics from output
    # llama-cli output format (new):
    # "[ Prompt: 1272.1 t/s | Generation: 23.3 t/s ]"
    # Old format also supported for compatibility:
    # "prompt eval time = 123.45 ms / 123.45 tokens per second / 123 tokens"
    # "eval time = 123.45 ms / 12.34 tokens per second / 123 tokens"

    local prompt_tps=""
    local eval_tps=""
    local prompt_tokens=""
    local eval_tokens=""
    local prompt_ms=""
    local eval_ms=""
    local load_ms=""

    # Try new format first
    local new_format_line=$(grep -i '\[ Prompt:' "$output_file" 2>/dev/null)
    if [ -n "$new_format_line" ]; then
        # Parse new format: [ Prompt: 1272.1 t/s | Generation: 23.3 t/s ]
        prompt_tps=$(echo "$new_format_line" | grep -oP 'Prompt:\s*\K[0-9.]+(?=\s*t/s)' 2>/dev/null || echo "$new_format_line" | sed -n 's/.*Prompt:[[:space:]]*\([0-9.]*\)[[:space:]]*t.*/\1/p')
        eval_tps=$(echo "$new_format_line" | grep -oP 'Generation:\s*\K[0-9.]+(?=\s*t/s)' 2>/dev/null || echo "$new_format_line" | sed -n 's/.*Generation:[[:space:]]*\([0-9.]*\)[[:space:]]*t.*/\1/p')

        # For new format, parse token counts from llama-cli verbose output
        prompt_tokens=$(grep -i "prompt eval time" "$output_file" 2>/dev/null | sed -n 's/.*\[ \([0-9]* \)tokens.*/\1/p' | head -1)
        eval_tokens=$(grep -i "eval time" "$output_file" 2>/dev/null | grep -v "prompt eval" | sed -n 's/.*\[ \([0-9]* \)tokens.*/\1/p' | head -1)

        # Fallback: estimate tokens (rough approximation: 1 token ~ 4 characters)
        if [ -z "$prompt_tokens" ] || [ "$prompt_tokens" = "0" ]; then
            prompt_tokens=$(awk "BEGIN {printf \"%.0f\", length(\"$PROMPT\") / 4 + 1}")
        fi
        if [ -z "$eval_tokens" ] || [ "$eval_tokens" = "0" ]; then
            eval_tokens=$N_PRED
        fi

        # Calculate ms from t/s
        prompt_ms=$(awk "BEGIN {printf \"%.1f\", $prompt_tokens / $prompt_tps * 1000}")
        eval_ms=$(awk "BEGIN {printf \"%.1f\", $eval_tokens / $eval_tps * 1000}")
    else
        # Try old format
        prompt_tps=$(grep 'prompt eval time' "$output_file" 2>/dev/null | sed 's/.*\/[[:space:]]*\([0-9.]*\)[[:space:]]*tokens.*/\1/' | head -1)
        eval_tps=$(grep 'eval time' "$output_file" 2>/dev/null | sed 's/.*\/[[:space:]]*\([0-9.]*\)[[:space:]]*tokens.*/\1/' | head -1)
        prompt_ms=$(grep 'prompt eval time' "$output_file" 2>/dev/null | sed 's/.*=[[:space:]]*\([0-9.]*\)[[:space:]]*ms.*/\1/' | head -1)
        eval_ms=$(grep 'eval time' "$output_file" 2>/dev/null | grep -v 'prompt eval time' | sed 's/.*=[[:space:]]*\([0-9.]*\)[[:space:]]*ms.*/\1/' | head -1)
        prompt_tokens=$(grep 'prompt eval time' "$output_file" 2>/dev/null | sed -n 's/.*\/[[:space:]]*[0-9.]*[[:space:]]*tokens per second[[:space:]]*\/[[:space:]]*\([0-9]*\)[[:space:]]*tokens.*/\1/p' | head -1)
        eval_tokens=$(grep 'eval time' "$output_file" 2>/dev/null | grep -v 'prompt eval' | sed -n 's/.*\/[[:space:]]*[0-9.]*[[:space:]]*tokens per second[[:space:]]*\/[[:space:]]*\([0-9]*\)[[:space:]]*tokens.*/\1/p' | head -1)
    fi

    # Normalize empty to 0
    prompt_tps="${prompt_tps:-0}"
    eval_tps="${eval_tps:-0}"
    prompt_ms="${prompt_ms:-0}"
    eval_ms="${eval_ms:-0}"
    prompt_tokens="${prompt_tokens:-0}"
    eval_tokens="${eval_tokens:-0}"

    local load_ms=$(grep 'load time' "$output_file" 2>/dev/null | sed 's/.*=[[:space:]]*\([0-9.]*\)[[:space:]]*ms.*/\1/' | head -1)
    load_ms="${load_ms:-0}"

    # Create JSON result
    cat > "$json_file" <<EOF
{
    "config": "$config_name",
    "iteration": $iteration,
    "n_tokens_prompt": $prompt_tokens,
    "n_tokens_predicted": $eval_tokens,
    "n_ctx": $N_CTX,
    "n_threads": $N_THREADS,
    "t_prompt_processing_ms": $prompt_ms,
    "t_prompt_tokens_per_second": $prompt_tps,
    "t_eval_ms": $eval_ms,
    "t_tokens_per_second": $eval_tps,
    "t_load_ms": $load_ms,
    "t_total_ms": $(awk "BEGIN {print $total_time * 1000}"),
    "extra_args": "$extra_args"
}
EOF

    log "  -> prompt: ${prompt_tps} t/s (${prompt_ms}ms, ${prompt_tokens} tok) | generation: ${eval_tps} t/s (${eval_ms}ms, ${eval_tokens} tok)"
}

# ============================================================================
# Main
# ============================================================================

main() {
    log "========================================"
    log "KV Cache Optimization Benchmark"
    log "========================================"
    log "Results directory: $RESULTS_DIR"
    log "Model: $MODEL"
    log "Iterations: $N_ITERATIONS"
    log "Threads: $N_THREADS"
    log ""

    check_dependencies

    # Benchmark configurations
    declare -A CONFIGS=(
        ["baseline"]=""
        ["madvise"]="--kv-madvise"
        ["prefetch"]="--kv-prefetch"
        ["block64"]="--kv-block-size 64"
        ["block128"]="--kv-block-size 128"
        ["block256"]="--kv-block-size 256"
        ["full"]="--kv-madvise --kv-prefetch --kv-block-size 128"
    )

    # Run benchmarks
    for config in baseline madvise prefetch block64 block128 block256 full; do
        log ""
        log "========================================"

        for ((i=1; i<=N_ITERATIONS; i++)); do
            run_benchmark "$config" "${CONFIGS[$config]}" "$i"
            # Small cooldown between iterations
            sleep 1
        done
    done

    # Combine all JSON results into a single file
    log ""
    log "Combining results..."
    cat > "${RESULTS_DIR}/all_results.json" <<EOF
[
EOF

    local first=true
    for json_file in "$RESULTS_DIR"/*.json; do
        if [[ "$json_file" == *"all_results.json" ]]; then
            continue
        fi
        if [ "$first" = true ]; then
            cat "$json_file" >> "${RESULTS_DIR}/all_results.json"
            first=false
        else
            echo "," >> "${RESULTS_DIR}/all_results.json"
            cat "$json_file" >> "${RESULTS_DIR}/all_results.json"
        fi
    done

    echo "]" >> "${RESULTS_DIR}/all_results.json"

    # Run analysis if Python is available
    if command -v python3 >/dev/null 2>&1; then
        log ""
        log "Running analysis..."
        python3 analyze-benchmark.py "$RESULTS_DIR" --detailed || true
    fi

    log ""
    log "========================================"
    log "Benchmark complete!"
    log "Results saved to: $RESULTS_DIR"
    log ""
    log "To analyze results later:"
    log "  python3 analyze-benchmark.py $RESULTS_DIR --detailed --csv --plots"
    log "========================================"
}

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --iterations)
            N_ITERATIONS="$2"
            shift 2
            ;;
        --n-pred)
            N_PRED="$2"
            shift 2
            ;;
        --n-ctx)
            N_CTX="$2"
            shift 2
            ;;
        --threads)
            N_THREADS="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model PATH        Path to model file (or set MODEL env var)"
            echo "  --iterations N      Number of iterations per config (default: 3)"
            echo "  --n-pred N          Tokens to generate (default: 256)"
            echo "  --n-ctx N           Context size (default: 4096)"
            echo "  --threads N         Number of threads (default: nproc)"
            echo ""
            echo "Environment variables:"
            echo "  MODEL               Path to model file"
            echo "  N_ITERATIONS        Iterations per config"
            echo "  N_PRED              Tokens to generate"
            echo "  N_CTX               Context size"
            echo "  N_THREADS           CPU threads"
            exit 0
            ;;
        *)
            error "Unknown option: $1. Use --help for usage."
            ;;
    esac
done

main
