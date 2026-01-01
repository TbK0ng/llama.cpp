#!/bin/bash
# Test with larger model and longer context

set -e

MODEL="${MODEL:-}"
BINARY="./build/bin/llama-cli"

if [ -z "$MODEL" ]; then
    echo "Error: Please set MODEL environment variable"
    echo "Usage: MODEL=/path/to/model.gguf bash test-large-context.sh"
    exit 1
fi

echo "=========================================="
echo "Testing with Large Context"
echo "Model: $MODEL"
echo "=========================================="

# 方案 1: 使用文件输入长文本 (推荐)
# 创建一个包含 ~5000 tokens 的长 prompt
LONG_PROMPT_FILE="/tmp/long_prompt.txt"
cat > "$LONG_PROMPT_FILE" << 'EOF'
In the beginning, there was only darkness, and from that darkness emerged the first light of consciousness. This is a story that spans across countless generations, telling the tale of heroes and villains, of great empires rising and falling, of discoveries that changed the very fabric of reality itself.

[Repeat this paragraph to create a very long prompt - approximately 5000 tokens]

Chapter 1: The Awakening
The ancient prophecies had foretold of this moment, when the stars would align and a new era would begin. The scholars had studied the texts for centuries, debating every nuance and interpretation, yet none could have predicted the magnitude of what was to come.

The journey began in the unlikeliest of places - a small village nestled in the mountains, far from the centers of power and learning. It was here that a young student discovered an artifact that would challenge everything humanity thought it knew about its origins.

Chapter 2: The Discovery
The artifact was unlike anything ever seen before. Its surface seemed to shimmer with an inner light, and symbols covered every facet, each one telling a piece of a story that stretched back to the dawn of civilization itself. As the scholars examined it, they realized that this was no ordinary archaeological find - it was a message, left by a civilization that had mastered technologies beyond human comprehension.

The implications were staggering. If this message was genuine, then everything humanity believed about its place in the universe would need to be reconsidered. The scientific community was divided, with some hailing it as the discovery of the millennium, while others dismissed it as an elaborate hoax.

Chapter 3: The Expedition
A team was assembled - the brightest minds from every field, equipped with the most advanced technology available. Their mission was to follow the clues contained in the artifact, to trace them back to their source, and to make contact with whoever had left this message.

The journey would take them to the far corners of the Earth, from frozen wastelands to scorching deserts, from the depths of the ocean to the heights of the atmosphere. Along the way, they would face challenges that tested not only their scientific knowledge but their very humanity itself.

Each clue they uncovered led to more questions, each answer spawned a dozen new mysteries. The artifact was like a puzzle with infinite layers, each one revealing a deeper truth about the nature of reality itself.

[Continue this pattern to create a very long text...]
EOF

# 扩展文件到约 5000 tokens (通过重复内容)
for i in {1..20}; do
    echo "Chapter $i: The continuation of the epic journey..." >> "$LONG_PROMPT_FILE"
    echo "The exploration continued, revealing more secrets of the ancient civilization." >> "$LONG_PROMPT_FILE"
    cat >> "$LONG_PROMPT_FILE" << 'INNEREOF'
The ancient texts spoke of technologies that could manipulate the fabric of space and time itself. They described machines that could harness the power of stars, weapons that could level mountains, and medical advances that could cure any disease.

But more than technology, these texts contained wisdom - philosophical insights that challenged modern understanding of consciousness, ethics, and the very meaning of existence. The scholars who studied them found their worldviews transformed, unable to look at reality the same way again.

The implications were enormous. If even a fraction of what these texts described was true, then humanity stood on the precipice of a new era - one that could lead to unparalleled advancement or total destruction.

As the research continued, tensions grew. Governments wanted to control the technology, corporations wanted to profit from it, and religious groups saw it as either divine revelation or demonic temptation. The artifact that was meant to unite humanity threatened to tear it apart.
INNEREOF
done

echo "Created long prompt file: $LONG_PROMPT_FILE"
echo "File size: $(wc -c < "$LONG_PROMPT_FILE") bytes"

echo ""
echo "=========================================="
echo "Test 1: Baseline with long context"
echo "=========================================="
$BINARY -m "$MODEL" \
    -f "$LONG_PROMPT_FILE" \
    -n 512 \
    -c 32768 \
    -t 20 \
    --color off

echo ""
echo "=========================================="
echo "Test 2: Block layout with long context"
echo "=========================================="
$BINARY -m "$MODEL" \
    -f "$LONG_PROMPT_FILE" \
    -n 512 \
    -c 32768 \
    -t 20 \
    --kv-block-size 128 \
    --color off

echo ""
echo "=========================================="
echo "Test 3: Full optimization with long context"
echo "=========================================="
$BINARY -m "$MODEL" \
    -f "$LONG_PROMPT_FILE" \
    -n 512 \
    -c 32768 \
    -t 20 \
    --kv-madvise --kv-prefetch --kv-block-size 128 \
    --color off

echo ""
echo "=========================================="
echo "Analysis:"
echo "- Check if prompt processing time is lower with optimizations"
echo "- Check if generation speed is more consistent (less variance)"
echo "=========================================="
