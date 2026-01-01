# KV Cache Optimization Benchmark Guide

This document describes how to benchmark the KV cache optimizations (A1, A2, A3) in llama.cpp, specifically for WSL2/Kali Linux environments.

## Environment Considerations

### WSL2 Limitations
The following features have limited or no support in WSL2:
- **perf counter**: Not fully supported in WSL2 (use alternative metrics)
- **madvise(MADV_HUGEPAGE)**: May not work consistently
- **CPU frequency scaling**: WSL2 has limited control

### Recommended Metrics in WSL2
- **Tokens/second (t/s)**: Primary throughput metric
- **Total eval time**: Overall execution time
- **Memory usage**: Via `/proc/self/status` or `time -v`

## Prerequisites

```bash
# Build llama.cpp (if not already built)
cmake -B build
cmake --build build --config Release

# Set ulimit for mlock tests (optional, for --kv-mlock)
ulimit -l unlimited 2>/dev/null || echo "Note: mlock may not work in WSL2"
```

## Test Model

Use a model appropriate for your system. For testing:
- Small: Qwen2-0.5B-Instruct-Q4_K_M.gguf (~300MB)
- Medium: Llama-3.2-3B-Instruct-Q4_K_M.gguf (~2GB)
- Large: Llama-3.1-8B-Instruct-Q4_K_M.gguf (~5GB)

```bash
export MODEL=/path/to/your/model.gguf
```

## Benchmark Methodology

### Test Scenarios

| Scenario | Description | Purpose |
|----------|-------------|---------|
| **Prompt Processing** | Long prompt, short generation | Tests KV cache write performance |
| **Decode-Heavy** | Short prompt, long generation | Tests KV cache read performance |
| **Long Context** | Max context window | Tests KV cache scaling |
| **Multi-Turn** | Multiple conversations | Tests KV cache reuse |

### Parameters

```bash
# Common parameters
N_PRED=8192 # Tokens to generate
N_CTX=32768 # Context size
N_THREADS=$(nproc)   # Use all CPU cores
```

### Optimization Combinations

| Config | Parameters | Description |
|--------|------------|-------------|
| **baseline** | `(none)` | No KV optimizations |
| **madvise** | `--kv-madvise` | Huge page hints |
| **prefetch** | `--kv-prefetch` | CPU prefetching |
| **block64** | `--kv-block-size 64` | 64-token blocks |
| **block128** | `--kv-block-size 128` | 128-token blocks |
| **block256** | `--kv-block-size 256` | 256-token blocks |
| **full** | All above | Full optimization stack |

## Manual Benchmark Commands

### Baseline
```bash
./build/bin/llama-cli \
    -m "$MODEL" \
    -p "Once upon a time, in a land far away, there lived a brave knight who embarked on an epic journey to find the legendary treasure hidden within the mysterious depths of an ancient castle. The journey was filled with dangerous challenges, including dragons, traps, and dark forests that tested the knight's courage and determination at every turn. Along the way, the knight met wise wizards who provided guidance, fellow adventurers who became allies, and encountered mysterious creatures that held secrets to the treasure's location." \
    -n $N_PRED \
    -c $N_CTX \
    -t $N_THREADS \
    --seed 42
```

### Individual Optimizations
```bash
# Madvise only
./build/bin/llama-cli -m "$MODEL" -p "Once upon a time..." -n $N_PRED -c $N_CTX -t $N_THREADS --kv-madvise --seed 42

# Prefetch only
./build/bin/llama-cli -m "$MODEL" -p "Once upon a time..." -n $N_PRED -c $N_CTX -t $N_THREADS --kv-prefetch --seed 42

# Block layout only
./build/bin/llama-cli -m "$MODEL" -p "Once upon a time..." -n $N_PRED -c $N_CTX -t $N_THREADS --kv-block-size 128 --seed 42
```

### Full Optimization
```bash
./build/bin/llama-cli \
    -m "$MODEL" \
    -p "Once upon a time..." \
    -n $N_PRED \
    -c $N_CTX \
    -t $N_THREADS \
    --kv-madvise \
    --kv-prefetch \
    --kv-block-size 128 \
    --seed 42
```

## Automated Benchmark Script

See `benchmark-kv-opts.sh` for automated testing across all configurations.

## Data Collection Format

Each benchmark run outputs data in JSON format:

```json
{
    "config": "baseline",
    "n_tokens_prompt": 128,
    "n_tokens_predicted": 256,
    "t_prompt_processing_ms": 1234.56,
    "t_tokens_per_second": 45.67,
    "t_total_ms": 7890.12,
    "kv_cache_size_bytes": 123456789
}
```

## Analysis Scripts

See `analyze-benchmark.py` for:
- CSV export of results
- Statistical comparison (mean, std dev, confidence intervals)
- Performance improvement calculation
- Visualization plots (if matplotlib available)

## Expected Results

Based on optimization types:

| Optimization | Decode Improvement | Prompt Improvement |
|--------------|-------------------|-------------------|
| baseline | 1.00x | 1.00x |
| madvise | 1.02-1.08x | 1.01-1.05x |
| prefetch | 1.01-1.05x | 1.00-1.02x |
| block64 | 1.05-1.15x | 1.02-1.08x |
| block128 | 1.08-1.20x | 1.03-1.10x |
| block256 | 1.10-1.25x | 1.04-1.12x |
| full | 1.15-1.35x | 1.05-1.15x |

*Note: Actual results vary based on CPU, cache sizes, and model characteristics.*

## Quick Start

```bash
# 1. Set your model path
export MODEL=/path/to/model.gguf

# 2. Run automated benchmarks
bash benchmark-kv-opts.sh

# 3. Analyze results
python3 analyze-benchmark.py ./benchmark-results-$(date +%Y%m%d-%H%M%S)
```

## Troubleshooting

### WSL2-Specific Issues

1. **Inconsistent results**: Close other applications, run multiple iterations
2. **mlock errors**: Expected in WSL2, skip `--kv-mlock`
3. **Slow I/O**: Place model in WSL2 filesystem (not /mnt/c)

### Verifying Optimizations Are Active

```bash
# Check if parameters are recognized
./build/bin/llama-cli --help | grep -E "kv-(madvise|prefetch|block-size)"

# Enable debug output (if available)
LLAMA_KV_DEBUG=1 ./build/bin/llama-cli -m "$MODEL" -p "test" -n 10
```
