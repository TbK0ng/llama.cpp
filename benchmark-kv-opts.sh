#!/bin/bash
# llama.cpp KV Cache Optimization Benchmark Script (Fast Mode)
# Optimized for quick iteration and meaningful results
# Linux only

set -e

# ============================================================================
# Configuration
# ============================================================================

MODEL="${MODEL:-./qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf}"
BINARY="./build/bin/llama-cli"

# Output directory
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
RESULTS_DIR="./benchmark-results-${TIMESTAMP}"
mkdir -p "$RESULTS_DIR"

# ============================================================================
# Mode Selection (via command line)
# ============================================================================

MODE="${MODE:-quick}"  # quick | standard | thorough | longctx

# Clear any environment variables that might interfere
unset N_PRED N_CTX N_ITERATIONS THREADS COOLDOWN

# Flags to track if user provided these values via command line
_USER_PROVIDED_N_PRED=0
_USER_PROVIDED_N_CTX=0
_USER_PROVIDED_N_ITERATIONS=0
_USER_PROVIDED_THREADS=0

# Temporary storage for user-provided values
_USER_N_PRED=""
_USER_N_CTX=""
_USER_N_ITERATIONS=""
_USER_THREADS=""

# ============================================================================
# Test Prompt (Medium length ~100 tokens)
# ============================================================================

PROMPT="Explain the concept of machine learning and its applications in modern technology, including deep learning, neural networks, and how these technologies are transforming industries such as healthcare, finance, and transportation."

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

progress() {
    local current=$1
    local total=$2
    local config=$3
    local percent=$((current * 100 / total))
    printf "\r[%3d%%] %s (%d/%d)" "$percent" "$config" "$current" "$total"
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

    # Check if nproc is available
    if ! command -v nproc &> /dev/null; then
        log "Warning: nproc not found, using default 4 threads"
        THREADS="${THREADS:-4}"
    fi

    log "Dependencies OK. Binary: $BINARY"
    log "Model: $MODEL"
    log "Mode: $MODE (N_PRED=$N_PRED, N_CTX=$N_CTX, N_ITERATIONS=$N_ITERATIONS, THREADS=$THREADS)"
}

# ============================================================================
# Benchmark Configurations
# ============================================================================

declare -a CONFIG_NAMES=(
    "baseline"
    "madvise"
    "prefetch"
    "block64"
    "block128"
    "block256"
    "full"
)

declare -a CONFIG_ARGS=(
    ""
    "--kv-madvise"
    "--kv-prefetch"
    "--kv-block-size 64"
    "--kv-block-size 128"
    "--kv-block-size 256"
    "--kv-madvise --kv-prefetch --kv-block-size 128"
)

TOTAL_CONFIGS=${#CONFIG_NAMES[@]}
TOTAL_RUNS=$((TOTAL_CONFIGS * N_ITERATIONS))

# ============================================================================
# Benchmark Function
# ============================================================================

run_benchmark() {
    local config_idx=$1
    local config_name=$2
    local extra_args=$3
    local iteration=$4

    local output_file="${RESULTS_DIR}/${config_name}_iter${iteration}.txt"
    local json_file="${RESULTS_DIR}/${config_name}_iter${iteration}.json"

    local run_num=$(((config_idx - 1) * N_ITERATIONS + iteration))

    progress "$run_num" "$TOTAL_RUNS" "$config_name"

    # Run llama-cli
    $BINARY \
        -m "$MODEL" \
        -p "$PROMPT" \
        -n "$N_PRED" \
        -c "$N_CTX" \
        -t "$THREADS" \
        $extra_args \
        --seed 42 \
        --show-timings \
        --color off \
        -st \
        2>&1 | tee "$output_file" >/dev/null

    # Parse metrics from output
    local prompt_tps="0"
    local eval_tps="0"
    local prompt_tokens="0"
    local eval_tokens="0"

    # Try new format: [ Prompt: 114.1 t/s | Generation: 10.2 t/s ]
    if [ -f "$output_file" ]; then
        local prompt_line=$(grep "Prompt:" "$output_file" 2>/dev/null | grep "Generation:" | head -1)
        if [ -n "$prompt_line" ]; then
            # Extract values using more robust parsing
            # Handle both "Prompt: X.X" and "Prompt:X.X" formats
            prompt_tps=$(echo "$prompt_line" | sed -n 's/.*Prompt[[:space:]]*:[[:space:]]*\([0-9.]*\).*/\1/p')
            eval_tps=$(echo "$prompt_line" | sed -n 's/.*Generation[[:space:]]*:[[:space:]]*\([0-9.]*\).*/\1/p')

            # Set defaults if parsing failed
            prompt_tps="${prompt_tps:-0}"
            eval_tps="${eval_tps:-0}"
        fi

        # Estimate tokens (if we have valid t/s)
        if [ "$prompt_tps" != "0" ]; then
            prompt_tokens=$(awk "BEGIN {printf \"%.0f\", length(\"$PROMPT\") / 4 + 1}")
        fi
        eval_tokens=$N_PRED
    fi

    # Calculate times (handle division by zero)
    local prompt_ms="0"
    local eval_ms="0"
    local total_ms="0"

    if [ "$prompt_tps" != "0" ] && [ "$prompt_tokens" != "0" ]; then
        prompt_ms=$(awk "BEGIN {printf \"%.1f\", $prompt_tokens / $prompt_tps * 1000}")
    fi
    if [ "$eval_tps" != "0" ] && [ "$eval_tokens" != "0" ]; then
        eval_ms=$(awk "BEGIN {printf \"%.1f\", $eval_tokens / $eval_tps * 1000}")
    fi
    total_ms=$(awk "BEGIN {printf \"%.1f\", $prompt_ms + $eval_ms}")

    # Debug: log parsed values
    if [ "$DEBUG" = "1" ]; then
        log "Debug $config_name iter$iteration: prompt_tps=$prompt_tps, eval_tps=$eval_tps"
    fi

    # Create JSON result
    cat > "$json_file" <<EOF
{
    "config": "$config_name",
    "iteration": $iteration,
    "mode": "$MODE",
    "n_tokens_prompt": $prompt_tokens,
    "n_tokens_predicted": $eval_tokens,
    "n_ctx": $N_CTX,
    "n_threads": $THREADS,
    "t_prompt_processing_ms": $prompt_ms,
    "t_prompt_tokens_per_second": $prompt_tps,
    "t_eval_ms": $eval_ms,
    "t_tokens_per_second": $eval_tps,
    "t_total_ms": $total_ms
}
EOF

    echo ""
}

# ============================================================================
# Summary and Analysis
# ============================================================================

print_summary() {
    echo ""
    echo "========================================"
    echo "Benchmark Summary"
    echo "========================================"
    echo ""

    # Parse all results
    printf "%-20s %12s %12s %12s\n" "Config" "Prompt t/s" "Gen t/s" "Total Time (s)"

    for config_name in "${CONFIG_NAMES[@]}"; do
        local avg_prompt_tps=0
        local avg_eval_tps=0
        local avg_total_time=0
        local count=0

        for ((i=1; i<=N_ITERATIONS; i++)); do
            local json_file="${RESULTS_DIR}/${config_name}_iter${i}.json"
            if [ -f "$json_file" ]; then
                local p_tps=$(grep '"t_prompt_tokens_per_second"' "$json_file" | sed 's/.*: \([0-9.]*\).*/\1/')
                local e_tps=$(grep '"t_tokens_per_second"' "$json_file" | sed 's/.*: \([0-9.]*\).*/\1/')
                local t_time=$(grep '"t_total_ms"' "$json_file" | sed 's/.*: \([0-9.]*\).*/\1/')

                avg_prompt_tps=$(awk "BEGIN {print $avg_prompt_tps + $p_tps}")
                avg_eval_tps=$(awk "BEGIN {print $avg_eval_tps + $e_tps}")
                avg_total_time=$(awk "BEGIN {print $avg_total_time + $t_time}")
                count=$((count + 1))
            fi
        done

        if [ $count -gt 0 ]; then
            avg_prompt_tps=$(awk "BEGIN {printf \"%.2f\", $avg_prompt_tps / $count}")
            avg_eval_tps=$(awk "BEGIN {printf \"%.2f\", $avg_eval_tps / $count}")
            avg_total_time=$(awk "BEGIN {printf \"%.2f\", $avg_total_time / $count / 1000}")
            printf "%-20s %12s %12s %12.2f\n" "$config_name" "$avg_prompt_tps" "$avg_eval_tps" "$avg_total_time"
        fi
    done

    echo ""
    echo "========================================"
    echo "Improvements over Baseline"
    echo "========================================"
    echo ""

    # Calculate baseline
    local baseline_prompt=0
    local baseline_eval=0
    local baseline_count=0

    for ((i=1; i<=N_ITERATIONS; i++)); do
        local json_file="${RESULTS_DIR}/baseline_iter${i}.json"
        if [ -f "$json_file" ]; then
            local p_tps=$(grep '"t_prompt_tokens_per_second"' "$json_file" | sed 's/.*: \([0-9.]*\).*/\1/')
            local e_tps=$(grep '"t_tokens_per_second"' "$json_file" | sed 's/.*: \([0-9.]*\).*/\1/')

            baseline_prompt=$(awk "BEGIN {print $baseline_prompt + $p_tps}")
            baseline_eval=$(awk "BEGIN {print $baseline_eval + $e_tps}")
            baseline_count=$((baseline_count + 1))
        fi
    done

    baseline_prompt=$(awk "BEGIN {printf \"%.2f\", $baseline_prompt / $baseline_count}")
    baseline_eval=$(awk "BEGIN {printf \"%.2f\", $baseline_eval / $baseline_count}")

    # Compare each config to baseline
    for config_name in madvise prefetch block64 block128 block256 full; do
        local avg_prompt=0
        local avg_eval=0
        local count=0

        for ((i=1; i<=N_ITERATIONS; i++)); do
            local json_file="${RESULTS_DIR}/${config_name}_iter${i}.json"
            if [ -f "$json_file" ]; then
                local p_tps=$(grep '"t_prompt_tokens_per_second"' "$json_file" | sed 's/.*: \([0-9.]*\).*/\1/')
                local e_tps=$(grep '"t_tokens_per_second"' "$json_file" | sed 's/.*: \([0-9.]*\).*/\1/')

                avg_prompt=$(awk "BEGIN {print $avg_prompt + $p_tps}")
                avg_eval=$(awk "BEGIN {print $avg_eval + $e_tps}")
                count=$((count + 1))
            fi
        done

        if [ $count -gt 0 ]; then
            avg_prompt=$(awk "BEGIN {printf \"%.2f\", $avg_prompt / $count}")
            avg_eval=$(awk "BEGIN {printf \"%.2f\", $avg_eval / $count}")

            local prompt_imp="N/A"
            local eval_imp="N/A"

            # Avoid division by zero
            if [ "$baseline_prompt" != "0" ] && [ "$baseline_prompt" != "0.00" ]; then
                prompt_imp=$(awk "BEGIN {printf \"%.1f\", ($avg_prompt - $baseline_prompt) / $baseline_prompt * 100}")
            fi
            if [ "$baseline_eval" != "0" ] && [ "$baseline_eval" != "0.00" ]; then
                eval_imp=$(awk "BEGIN {printf \"%.1f\", ($avg_eval - $baseline_eval) / $baseline_eval * 100}")
            fi

            printf "%-20s %12s %12s\n" "$config_name" "${prompt_imp}%" "${eval_imp}%"
        fi
    done

    echo ""
    echo "Results saved to: $RESULTS_DIR"
}

# ============================================================================
# Main
# ============================================================================

main() {
    local START_TIME=$(date +%s)

    log "========================================"
    log "KV Cache Optimization Benchmark"
    log "========================================"
    log "Mode: $MODE"
    log "Model: $MODEL"
    log "Configs: $TOTAL_CONFIGS"
    log "Iterations: $N_ITERATIONS"
    log "Total runs: $TOTAL_RUNS"
    log "Results: $RESULTS_DIR"
    log "========================================"
    log ""

    check_dependencies

    # Run benchmarks
    local run_num=0
    for ((config_idx=0; config_idx<TOTAL_CONFIGS; config_idx++)); do
        local config_name=${CONFIG_NAMES[$config_idx]}
        local extra_args=${CONFIG_ARGS[$config_idx]}

        for ((iteration=1; iteration<=N_ITERATIONS; iteration++)); do
            run_benchmark $((config_idx + 1)) "$config_name" "$extra_args" "$iteration"

            if [ $COOLDOWN -gt 0 ]; then
                sleep $COOLDOWN
            fi
        done
    done

    # Clear progress line
    echo ""

    local END_TIME=$(date +%s)
    local TOTAL_TIME=$((END_TIME - START_TIME))

    print_summary

    log "Total benchmark time: $((TOTAL_TIME / 60)) minutes"
}

# ============================================================================
# Command Line Arguments
# ============================================================================

while [[ $# -gt 0 ]]; do
    case $1 in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --model)
            MODEL="$2"
            shift 2
            ;;
        --iterations)
            _USER_N_ITERATIONS="$2"
            _USER_PROVIDED_N_ITERATIONS=1
            shift 2
            ;;
        --n-pred)
            _USER_N_PRED="$2"
            _USER_PROVIDED_N_PRED=1
            shift 2
            ;;
        --n-ctx)
            _USER_N_CTX="$2"
            _USER_PROVIDED_N_CTX=1
            shift 2
            ;;
        --threads)
            _USER_THREADS="$2"
            _USER_PROVIDED_THREADS=1
            shift 2
            ;;
        --debug)
            DEBUG=1
            shift 1
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Modes:"
            echo "  --mode quick      Quick validation (5-10 min)"
            echo "  --mode standard   Standard testing (15-25 min)"
            echo "  --mode thorough    Complete testing (45-60 min)"
            echo "  --mode longctx     Long context testing (20-30 min, N_CTX=8192)"
            echo ""
            echo "Options:"
            echo "  --model PATH       Path to model file"
            echo "  --mode MODE        Benchmark mode (quick/standard/thorough/longctx)"
            echo "  --iterations N    Iterations per config"
            echo "  --n-pred N         Tokens to generate"
            echo "  --n-ctx N          Context size"
            echo "  --threads N       CPU threads"
            echo "  --debug            Enable debug output"
            echo ""
            echo "Quick start:"
            echo "  $0                       # Quick mode (default)"
            echo "  $0 --mode standard       # Standard mode"
            echo "  $0 --mode longctx        # Long context (N_CTX=8192)"
            echo "  MODEL=./model.gguf $0    # Custom model"
            echo ""
            echo "Test configurations:"
            echo "  - baseline:     No optimizations"
            echo "  - madvise:      A1: Huge Page (MADV_HUGEPAGE)"
            echo "  - prefetch:     A3: KV cache prefetch"
            echo "  - block64:      A2: Block size 64"
            echo "  - block128:     A2: Block size 128"
            echo "  - block256:     A2: Block size 256"
            echo "  - full:         A1+A2+A3: All optimizations combined"
            exit 0
            ;;
        *)
            echo "Unknown option: $1. Use --help for usage."
            exit 1
            ;;
    esac
done

# ============================================================================
# Apply Mode Defaults
# ============================================================================

apply_mode_defaults() {
    case "$MODE" in
        quick)
            # Quick mode: 快速验证，5-10 分钟
            [ $_USER_PROVIDED_N_PRED -eq 0 ] && N_PRED=256 || N_PRED=$_USER_N_PRED
            [ $_USER_PROVIDED_N_CTX -eq 0 ] && N_CTX=4096 || N_CTX=$_USER_N_CTX
            [ $_USER_PROVIDED_N_ITERATIONS -eq 0 ] && N_ITERATIONS=1 || N_ITERATIONS=$_USER_N_ITERATIONS
            [ $_USER_PROVIDED_THREADS -eq 0 ] && THREADS=$(nproc) || THREADS=$_USER_THREADS
            COOLDOWN=0
            ;;
        standard)
            # Standard mode: 标准测试，15-25 分钟
            [ $_USER_PROVIDED_N_PRED -eq 0 ] && N_PRED=512 || N_PRED=$_USER_N_PRED
            [ $_USER_PROVIDED_N_CTX -eq 0 ] && N_CTX=8192 || N_CTX=$_USER_N_CTX
            [ $_USER_PROVIDED_N_ITERATIONS -eq 0 ] && N_ITERATIONS=2 || N_ITERATIONS=$_USER_N_ITERATIONS
            [ $_USER_PROVIDED_THREADS -eq 0 ] && THREADS=$(nproc) || THREADS=$_USER_THREADS
            COOLDOWN=1
            ;;
        thorough)
            # Thorough mode: 完整测试，45-60 分钟
            [ $_USER_PROVIDED_N_PRED -eq 0 ] && N_PRED=1024 || N_PRED=$_USER_N_PRED
            [ $_USER_PROVIDED_N_CTX -eq 0 ] && N_CTX=16384 || N_CTX=$_USER_N_CTX
            [ $_USER_PROVIDED_N_ITERATIONS -eq 0 ] && N_ITERATIONS=3 || N_ITERATIONS=$_USER_N_ITERATIONS
            [ $_USER_PROVIDED_THREADS -eq 0 ] && THREADS=$(nproc) || THREADS=$_USER_THREADS
            COOLDOWN=2
            ;;
        longctx)
            # Long context mode: 长上下文测试，验证 block alignment 效果，20-30 分钟
            [ $_USER_PROVIDED_N_PRED -eq 0 ] && N_PRED=512 || N_PRED=$_USER_N_PRED
            [ $_USER_PROVIDED_N_CTX -eq 0 ] && N_CTX=8192 || N_CTX=$_USER_N_CTX
            [ $_USER_PROVIDED_N_ITERATIONS -eq 0 ] && N_ITERATIONS=2 || N_ITERATIONS=$_USER_N_ITERATIONS
            [ $_USER_PROVIDED_THREADS -eq 0 ] && THREADS=$(nproc) || THREADS=$_USER_THREADS
            COOLDOWN=1
            ;;
        *)
            echo "Error: Unknown mode '$MODE'. Use: quick, standard, thorough, or longctx"
            exit 1
            ;;
    esac
}

# Apply mode defaults before running main
apply_mode_defaults

# Recalculate TOTAL_RUNS now that N_ITERATIONS is set
TOTAL_RUNS=$((TOTAL_CONFIGS * N_ITERATIONS))

main
