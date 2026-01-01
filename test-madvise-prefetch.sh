#!/bin/bash
# Test madvise and prefetch effectiveness with perf

set -e

MODEL="${MODEL:-}"
BINARY="./build/bin/llama-cli"
PROMPT="Once upon a time, in a land far away, there lived a brave knight who embarked on an epic journey."

if [ -z "$MODEL" ]; then
    echo "Error: MODEL not set"
    echo "Usage: MODEL=/path/to/model.gguf bash test-madvise-prefetch.sh"
    exit 1
fi

echo "========================================"
echo "Testing with perf counters"
echo "========================================"

# Check if perf is available
if ! command -v perf &> /dev/null; then
    echo "Error: perf not found. This script requires Linux perf tool."
    exit 1
fi

test_config() {
    local name="$1"
    local args="$2"

    echo ""
    echo "Testing: $name"
    echo "Args: $args"
    echo "----------------------------------------"

    perf stat -e page-faults,dTLB-load-misses,dTLB-loads,cache-misses,cache-references,instructions,cycles \
        $BINARY -m "$MODEL" -p "$PROMPT" -n 256 -c 4096 -t 20 $args --color off 2>&1 | grep -E "page-faults|dTLB|cache|instructions|cycles"

    echo ""
}

# Test baseline
test_config "baseline" ""

# Test madvise only
test_config "madvise" "--kv-madvise"

# Test prefetch only
test_config "prefetch" "--kv-prefetch"

# Test both
test_config "madvise+prefetch" "--kv-madvise --kv-prefetch"

echo "========================================"
echo "Analysis:"
echo "- Lower dTLB-load-misses / dTLB-loads ratio = better TLB hit rate"
echo "- Lower cache-misses / cache-references ratio = better cache hit rate"
echo "- Higher instructions / cycles ratio = better IPC (more work per cycle)"
echo "========================================"
