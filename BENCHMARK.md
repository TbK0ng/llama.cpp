# KV Cache 优化性能测试指南

## 测试目的

对比以下优化前后的性能差异：

| 优化 | CLI 参数 | 预期收益 |
|------|----------|---------|
| A1: madvise | `--kv-madvise` | 5-15% |
| A1: mlock | `--kv-mlock` | 2-5% |
| A3: 预取 | `--kv-prefetch` | 2-5% |
| A2: 分块布局 | `--kv-block-size N` | 10-30% |

## 前置准备

### 1. 确保项目已构建

```bash
cmake -B build
cmake --build build --config Release
```

### 2. 准备测试模型

下载一个 GGUF 格式模型，或使用现有模型：

```bash
# 示例：使用环境变量指定模型
export MODEL=/path/to/your/model.gguf
```

### 3. Linux 系统准备（如果使用 mlock）

```bash
# 增加内存锁定限制
ulimit -l unlimited
```

## 运行测试

### 方式一：使用自动化测试脚本（推荐）

```bash
# 设置模型路径
export MODEL=/path/to/your/model.gguf

# 运行完整测试套件
bash benchmark-kv-opts.sh

# 分析结果
python3 analyze-benchmark.py ./benchmark-results-<timestamp>
```

### 方式二：手动单项测试

```bash
# 1. 基线测试（无优化）
./build/bin/llama-cli -m model.gguf -p "The quick brown fox jumps over the lazy dog." -n 128 -c 4096 -t 4

# 2. A1: madvise
./build/bin/llama-cli -m model.gguf --kv-madvise -p "The quick brown fox jumps over the lazy dog." -n 128 -c 4096 -t 4

# 3. A1: mlock
./build/bin/llama-cli -m model.gguf --kv-mlock -p "The quick brown fox jumps over the lazy dog." -n 128 -c 4096 -t 4

# 4. A3: 预取
./build/bin/llama-cli -m model.gguf --kv-prefetch -p "The quick brown fox jumps over the lazy dog." -n 128 -c 4096 -t 4

# 5. A2: 分块布局（128）
./build/bin/llama-cli -m model.gguf --kv-block-size 128 -p "The quick brown fox jumps over the lazy dog." -n 128 -c 4096 -t 4

# 6. 完整组合
./build/bin/llama-cli -m model.gguf --kv-madvise --kv-mlock --kv-prefetch --kv-block-size 128 -p "The quick brown fox jumps over the lazy dog." -n 128 -c 4096 -t 4
```

## 测试参数说明

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `-m` | 模型路径 | 您的模型文件 |
| `-p` | 输入提示词 | 固定长度文本 |
| `-n` | 生成 token 数 | 128-512 |
| `-c` | 上下文大小 | 4096-8192 |
| `-t` | CPU 线程数 | CPU 核心数 |

## 关键指标

测试输出中关注以下指标：

1. **tokens/s** - 吞吐量，越高越好
2. **load time** - 模型加载时间
3. **prompt eval time** - 提示词处理时间
4. **eval time** - 输出生成时间

## 示例输出解读

```
load time =   1234.56 ms
prompt eval time =   456.78 ms / 10 tokens ( 45.68 ms per token, 21.90 tokens per second)
eval time =   789.12 ms / 128 tokens (  6.16 ms per token, 162.27 tokens per second)

total time =   2480.46 ms / 138 tokens
```

关键数值：**162.27 tokens per second**

## 测试矩阵

建议测试以下场景：

| 场景 | n_ctx | n_predict | 预期效果 |
|------|-------|-----------|---------|
| 短上下文 | 2048 | 64 | 基准 |
| 中等上下文 | 4096 | 128 | 标准测试 |
| 长上下文 | 8192 | 256 | A2 分块收益明显 |

## 注意事项

1. **多次测试**：每项配置运行 3 次取平均值
2. **清理缓存**：Linux 上运行 `echo 3 > /proc/sys/vm/drop_caches`
3. **固定 CPU 频率**：避免 CPU 动态调频影响结果
4. **关闭其他程序**：减少系统负载干扰

## 预期结果

根据理论分析：

```
基线:                      100.00 tok/s (1.00x)
A1: madvise:              105-115 tok/s (1.05-1.15x)
A1: mlock:                102-105 tok/s (1.02-1.05x)
A3: prefetch:             102-105 tok/s (1.02-1.05x)
A2: block 128:            110-130 tok/s (1.10-1.30x)
完整组合:                  120-150 tok/s (1.20-1.50x)
```

## 故障排查

### mlock 失败
```
error: failed to mlock kv cache
```
解决：`ulimit -l unlimited`

### 无明显提升
- 检查 KV cache 大小（太小则优化效果有限）
- 确认使用的是 CPU backend
- 运行多次取平均值

### segfault
- 检查是否在 Linux 系统上运行
- 某些优化仅在 Linux 上有效
