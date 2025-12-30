# llama.cpp KV Cache 优化开发日志

## 2025-12-30 - A1: 2MB 对齐与 madvise/mlock 优化

### 背景
根据 `todo.md` 中的优化建议，实现 A1 优化：2MB 对齐的大块连续分配、madvise、mlock。

### 实现方式
采用最小侵入方式，通过 CLI 参数控制，内部使用环境变量传递参数到 KV cache 分配处。

### 修改文件清单

#### 1. `include/llama.h`
- 在 `llama_context_params` 结构体添加：
  - `uint32_t kv_align_mb` - KV 缓存对齐（MB 为单位）
  - `bool kv_madvise` - 使用 MADV_HUGEPAGE
  - `bool kv_mlock` - 使用 mlock

#### 2. `src/llama-context.cpp`
- 在 `llama_context_default_params()` 设置默认值

#### 3. `common/common.h`
- 在 `common_params` 添加对应字段

#### 4. `common/common.cpp`
- 在 `common_context_params_to_llama()` 传递参数

#### 5. `common/arg.cpp`
- 添加 CLI 参数：
  - `--kv-align-mb N` - KV 缓存对齐（目前仅检查）
  - `--kv-madvise` - 启用大页建议
  - `--kv-mlock` - 锁定内存
- 参数设置时同步设置环境变量
- 添加 `#include <cstdlib>` 用于 setenv/snprintf

#### 6. `src/llama-kv-cache.cpp`
- 添加 `#include <cerrno>`
- KV cache 分配后读取环境变量并应用 mlock/posix_madvise
- 仅对 CPU backend ("CPU") 生效

### 使用方式

```bash
# 启用大页建议
./build/bin/llama-cli -m model.gguf --kv-madvise -p "Hello"

# 锁定 KV 缓存内存（需先 ulimit -l）
./build/bin/llama-cli -m model.gguf --kv-mlock -p "Hello"

# 组合使用
./build/bin/llama-cli -m model.gguf --kv-madvise --kv-mlock -p "Hello"

# 直接设置环境变量
LLAMA_KV_MADVISE=1 LLAMA_KV_MLOCK=1 ./build/bin/llama-cli -m model.gguf -p "Hello"

# 检查对齐状态（2MB = 2097152 bytes）
./build/bin/llama-cli -m model.gguf --kv-align-mb 2 -p "Hello"
```

### 注意事项
1. 仅 Linux 有效（mlock、posix_madvise）
2. --kv-mlock 需要增加 ulimit：`ulimit -l unlimited`
3. 当前 --kv-align-mb 仅检查对齐状态，实际对齐分配需修改 backend buffer type

### 预期收益
- **mlock**: 防止 KV cache 被 swap，减少延迟抖动（2-5%）
- **MADV_HUGEPAGE**: 减少页表开销，提升 TLB 命中率（5-15%，取决于 KV cache 大小）

### 待实现

#### A2: KV cache 分块/环形布局
- **风险**: 高，需要修改 attention 读路径
- **收益**: 10-30%（取决于 KV cache 大小和访问模式）
- **实现方案**:
  - 当前布局: `[n_embd, kv_size, n_stream]`
  - 分块布局: `[n_embd, kv_size/block_size, block_size, n_stream]`
  - 需要修改: `src/llama-kv-cache.cpp` 的 tensor 创建
  - 需要修改: ggml attention 内核的 KV gather 访问模式

#### A3: 预取优化
- **风险**: 低-中，需要深入 ggml 内核
- **收益**: 2-5%（不稳定）
- **实现方案**:
  - 在 KV cache 读取循环中添加 `__builtin_prefetch`
  - 需要修改: `ggml/src/ggml-cpu/ops.cpp` 中的 attention 计算
  - 考虑在 decode 循环中预取下一层/下一 head 的 KV 地址
