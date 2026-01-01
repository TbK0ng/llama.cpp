#!/bin/bash
# Simple test with long context generation

set -e

MODEL="${MODEL:-}"
BINARY="./build/bin/llama-cli"

if [ -z "$MODEL" ]; then
    echo "Error: MODEL not set"
    echo "Usage: MODEL=/path/to/model.gguf bash test-simple-large.sh"
    exit 1
fi

echo "=========================================="
echo "Simple Large Context Test"
echo "Model: $MODEL"
echo "=========================================="

# 使用中等长度的 prompt，但生成大量 tokens
PROMPT="Write a detailed story about a time traveler who visits ancient civilizations. Describe the people, culture, technology, and historical events they witness."

echo ""
echo "Prompt: $PROMPT"
echo ""

test_config() {
    local name="$1"
    local args="$2"

    echo "=========================================="
    echo "Test: $name"
    echo "Args: $args"
    echo "=========================================="

    time $BINARY -m "$MODEL" \
        -p "$PROMPT" \
        -n 4096 \
        -c 32768 \
        -t 20 \
        $args \
        --color off \
        -st
        2>&1 | tee "test_${name}.log"

    # Extract timings
    echo ""
    echo "Timings:"
    grep -E "Prompt:|Generation:|total time" "test_${name}.log" || echo "No timing info found"
    echo ""
}

# Test baseline
test_config "baseline" ""

# Test with block layout
test_config "block128" "--kv-block-size 128"

# Test with full optimization
test_config "full" "--kv-madvise --kv-prefetch --kv-block-size 128"

echo ""
echo "=========================================="
echo "Compare the generation times:"
echo "- Lower is better"
echo "- Check for consistency across multiple runs"
echo "=========================================="
