#!/bin/bash
# llama.cpp KV Cache 优化性能测试脚本
# 用于对比 A1、A2、A3 优化前后的性能差异

set -e

# 配置参数
MODEL="${MODEL:-./model.gguf}"  # 模型路径
PROMPT="${PROMPT:-"The quick brown fox jumps over the lazy dog. Explain this sentence in detail."}"
N_PREDICT="${N_PREDICT:-128}"   # 生成 token 数
N_CTX="${N_CTX:-4096}"          # 上下文大小
THREADS="${THREADS:-4}"         # CPU 线程数
REPEAT="${REPEAT:-3}"           # 重复测试次数

# 结果文件
RESULT_DIR="./benchmark-results-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$RESULT_DIR"

echo "===================================="
echo "llama.cpp KV Cache 优化性能测试"
echo "===================================="
echo "模型: $MODEL"
echo "Prompt: $PROMPT"
echo "生成 tokens: $N_PREDICT"
echo "上下文大小: $N_CTX"
echo "线程数: $THREADS"
echo "重复次数: $REPEAT"
echo "结果目录: $RESULT_DIR"
echo "===================================="
echo

# 检查模型文件
if [ ! -f "$MODEL" ]; then
    echo "错误: 模型文件不存在: $MODEL"
    echo "请设置 MODEL 环境变量，如: MODEL=/path/to/model.gguf $0"
    exit 1
fi

# 检查构建文件
if [ ! -f "./build/bin/llama-cli" ]; then
    echo "错误: llama-cli 未找到，请先构建项目"
    exit 1
fi

# 基础测试函数
run_benchmark() {
    local name="$1"
    local args="$2"
    local result_file="$RESULT_DIR/${name}.txt"

    echo "------------------------------------"
    echo "测试: $name"
    echo "参数: $args"
    echo "------------------------------------"

    # 清理缓存（Linux）
    if command -v sync &> /dev/null; then
        sync
    fi
    if [ -w /proc/sys/vm/drop_caches ]; then
        echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
    fi

    # 运行测试 REPEAT 次
    for i in $(seq 1 $REPEAT); do
        echo "第 $i/$REPEAT 次运行..."
        ./build/bin/llama-cli \
            -m "$MODEL" \
            -p "$PROMPT" \
            -n "$N_PREDICT" \
            -c "$N_CTX" \
            -t "$THREADS" \
            $args \
            2>&1 | tee -a "$result_file"
        echo
    done

    echo "完成: $name"
    echo
}

# 1. 基线测试（无优化）
run_benchmark "baseline" ""

# 2. A1: madvise 优化
run_benchmark "a1_madvise" "--kv-madvise"

# 3. A1: mlock 优化
run_benchmark "a1_mlock" "--kv-mlock"

# 4. A1: madvise + mlock
run_benchmark "a1_both" "--kv-madvise --kv-mlock"

# 5. A3: 预取优化
run_benchmark "a3_prefetch" "--kv-prefetch"

# 6. A2: 分块布局（不同块大小）
for block_size in 64 128 256; do
    run_benchmark "a2_block_${block_size}" "--kv-block-size $block_size"
done

# 7. 组合优化：madvise + prefetch
run_benchmark "comb_madvise_prefetch" "--kv-madvise --kv-prefetch"

# 8. 组合优化：madvise + prefetch + block 128
run_benchmark "comb_all_except_mlock" "--kv-madvise --kv-prefetch --kv-block-size 128"

# 9. 完整组合：所有优化
run_benchmark "comb_all" "--kv-madvise --kv-mlock --kv-prefetch --kv-block-size 128"

# 生成汇总报告
echo "===================================="
echo "测试完成！"
echo "===================================="
echo "结果目录: $RESULT_DIR"
echo

# 提取性能数据
echo "性能汇总:"
echo "===================================="

parse_results() {
    local file="$1"
    # 提取 tokens/s 和 load time
    # llama-cli 输出格式类似: "load time = 1234.56 ms" 和 "10.45 tokens/s"
    local tps=$(grep -oP '\d+\.\d+(?=\s*tokens/s)' "$file" 2>/dev/null | tail -1)
    local load_time=$(grep -oP '\d+\.\d+(?=\s*ms.*load)' "$file" 2>/dev/null | tail -1)

    if [ -n "$tps" ]; then
        printf "%-40s | %8.2f tok/s" "$(basename $file .txt)" "$tps"
        if [ -n "$load_time" ]; then
            printf " | %7.2f ms" "$load_time"
        fi
        echo
    fi
}

for file in "$RESULT_DIR"/*.txt; do
    parse_results "$file"
done

echo "===================================="
echo ""
echo "详细结果保存在: $RESULT_DIR/"
