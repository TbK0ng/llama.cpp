# llama.cpp KV Cache 进一步优化方案

本文档记录了未来可以实现的 KV cache 优化方案。

---

## 1. 动态 Block Size 选择 (Dynamic Block Size)

### 背景

当前实现要求用户手动指定 `--kv-block-size N`，但最优值取决于：
- CPU 缓存大小 (L1/L2/L3)
- 模型参数 (n_embd, n_layer)
- KV cache 大小 (kv_size)
- 系统页大小 (4KB vs 2MB huge page)

### 方案设计

#### 方案 A：基于缓存大小的自动选择

```cpp
// 在 llama_kv_cache 构造函数中
static uint32_t calculate_optimal_block_size(const llama_hparams& hparams) {
    // 获取 L3 缓存大小
    size_t l3_cache_size = get_l3_cache_size();  // 需要实现

    // 每个 token 的 KV cache 大小 (K + V)
    const size_t bytes_per_token = 2 * hparams.n_embd_v_gqa(0) * ggml_type_size(GGML_TYPE_F16);

    // 目标：一个 block 可以放入 L3 缓存
    // block_size = L3_cache_size / (n_layers * 2 * bytes_per_token_per_layer)
    const size_t n_layers = hparams.n_layer;
    const size_t bytes_per_layer = 2 * hparams.n_embd_k_gqa(0) * ggml_type_size(GGML_TYPE_F16);

    // 计算可以放入 L3 的 token 数
    size_t optimal_tokens = l3_cache_size / (n_layers * bytes_per_layer);

    // 向下取整到 2 的幂
    uint32_t block_size = 1;
    while (block_size * 2 <= optimal_tokens) {
        block_size *= 2;
    }

    // 限制在合理范围 [32, 512]
    return std::max(32u, std::min(512u, block_size));
}
```

**预期收益**：无需用户调参，自动获得最佳性能

**实现复杂度**：中等

#### 方案 B：基于硬件信息的自动选择

```cpp
// 使用 CPUID 指令获取缓存信息
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
static size_t get_l3_cache_size() {
    uint32_t eax, ebx, ecx, edx;

    // CPUID leaf 4, subleaf 2 gives L3 cache info
    __cpuid_count(4, 2, eax, ebx, ecx, edx);

    // Ways = (ebx >> 22) + 1
    // Line size = (ebx & 0xFFF) + 1
    // Sets = ecx + 1
    // Partitions = (edx & 0x03FFFC000) + 1

    uint32_t ways = (ebx >> 22) + 1;
    uint32_t line_size = (ebx & 0xFFF) + 1;
    uint32_t sets = ecx + 1;

    return (size_t)ways * line_size * sets;
}
#endif
```

**预期收益**：准确匹配硬件特性

**实现复杂度**：较高

#### 方案 C：运行时性能探测

```cpp
// 在推理启动时测试不同 block_size 的性能
static uint32_t benchmark_block_size(llama_context* ctx, const std::vector<uint32_t>& candidates) {
    double best_tps = 0.0;
    uint32_t best_size = candidates[0];

    for (uint32_t block_size : candidates) {
        // 设置 block_size
        // 运行少量推理步骤
        // 测量 tokens/second

        if (tps > best_tps) {
            best_tps = tps;
            best_size = block_size;
        }
    }

    return best_size;
}
```

**预期收益**：最优性能

**实现复杂度**：高，增加启动时间

### 推荐实现

**组合方案**：方案 A + 方案 B
1. 使用 CPUID 获取 L3 缓存大小
2. 根据模型参数计算最优 block_size
3. 提供环境变量覆盖：`LLAMA_KV_BLOCK_SIZE=0` 启用自动选择

### CLI 接口

```bash
# 自动选择 block_size
./build/bin/llama-cli -m model.gguf --kv-block-size 0 -p "Hello"

# 或使用环境变量
LLAMA_KV_BLOCK_SIZE=auto ./build/bin/llama-cli -m model.gguf -p "Hello"
```

---

## 2. NUMA 感知分配 (NUMA-Aware Allocation)

### 背景

在多 CPU socket 系统上，跨 socket 访问内存会增加延迟。当前实现使用默认分配器，可能将 KV cache 分配在远程 NUMA 节点。

### 方案设计

```cpp
#if defined(__linux__)
#include <numa.h>

// 在 KV cache 分配时
void* allocate_numa_aware(size_t size, int preferred_node) {
    if (numa_available() < 0) {
        // NUMA 不可用，使用默认分配
        return ggml_aligned_alloc(size, 128);
    }

    // 在本地 NUMA 节点分配
    void* ptr = numa_alloc_onnode(size, preferred_node);

    if (ptr == nullptr) {
        // 回退到默认分配
        return ggml_aligned_alloc(size, 128);
    }

    return ptr;
}

// 获取当前线程运行的 NUMA 节点
static int get_current_numa_node() {
    return numa_preferred();
}
#endif
```

### 预期收益

- 双 socket 系统：5-10%
- 四 socket 系统：10-20%

### 实现复杂度

中等

---

## 3. 跨层块对齐 (Cross-Layer Block Alignment)

### 背景

当前实现中，不同层的 KV cache 独立分配。如果同一位置的 KV cache 在不同层中对齐到相同的缓存行/页，可以提高并行处理效率。

### 方案设计

```cpp
// 在 KV cache 初始化时
struct aligned_layer_init {
    size_t base_addr;  // 所有层的对齐基准地址

    for (int il = 0; il < n_layer; ++il) {
        // 确保每层的 KV cache 起始地址在同一相对位置
        size_t layer_offset = il * layer_size_aligned;
        void* layer_addr = (char*)base_addr + layer_offset;

        layers[il].k = ggml_new_tensor_3d_on_buffer(..., layer_addr);
        layers[il].v = ggml_new_tensor_3d_on_buffer(..., layer_addr + k_size);
    }
};
```

### 预期收益

- 多层并行访问：3-5%
- 配合 prefetch 效果更佳

### 实现复杂度

高（需要修改 tensor 创建逻辑）

---

## 4. 智能预取 (Intelligent Prefetch)

### 背景

当前 A3 预取实现是固定的：每次预取下一层的前 4KB。这不是最优的，因为：
1. 不同层的访问模式可能不同
2. 可以根据实际的 token 生成速度动态调整

### 方案设计

#### 方案 A：自适应预取距离

```cpp
// 记录每层的访问时间
struct layer_access_stats {
    std::chrono::time_point<clock> last_access;
    uint32_t tokens_since_last_access;
};

// 根据访问频率决定预取距离
size_t calculate_prefetch_distance(int il) {
    auto& stats = layer_stats[il];

    if (tokens_since_last_access < 16) {
        // 访问频繁，预取更多
        return 8192;  // 8KB
    } else {
        // 访问不频繁，预取较少
        return 2048;  // 2KB
    }
}
```

#### 方案 B：基于块的预取

```cpp
// 当 kv_block_size > 0 时，以 block 为单位预取
if (kv_block_size > 0) {
    uint32_t current_block = n_kv / kv_block_size;
    uint32_t next_block = current_block + 1;

    if (next_block * kv_block_size < kv_size_padded) {
        // 预取下一个 block 的起始位置
        size_t next_block_offset = next_block * kv_block_size * n_embd * type_size;
        __builtin_prefetch((char*)k_data + next_block_offset, 0, 3);
    }
}
```

### 预期收益

- 自适应预取：3-7%
- 块预取：5-10%

### 实现复杂度

中等

---

## 5. 压缩感知布局 (Sparsity-Aware Layout)

### 背景

在许多场景中，不是所有 tokens 的 KV cache 都需要保留。例如：
- Attention scores 低的 tokens
- 重复的 tokens
- 停止词 tokens

### 方案设计

#### 方案 A：稀疏索引

```cpp
struct sparse_kv_cache {
    std::vector<uint32_t> active_token_indices;  // 活跃 token 索引
    ggml_tensor* compact_kv;  // 紧凑存储的 KV cache

    // 只保留重要的 tokens
    void compact(const std::vector<float>& attention_scores) {
        // 根据注意力分数选择 top-k tokens
        // 重新排列 KV cache
    }
};
```

#### 方案 B：分层存储

```cpp
// 热数据：使用 F16，快速访问
// 冷数据：使用 Q4_K，节省内存
struct tiered_kv_cache {
    ggml_tensor* hot_kv;   // 最近访问的 tokens (F16)
    ggml_tensor* cold_kv;  // 较早的 tokens (Q4_K量化)

    void promote_to_hot(uint32_t token_idx) {
        // 从 cold_kv 复制到 hot_kv
    }
};
```

### 预期收益

- 稀疏索引：10-30% (取决于稀疏度)
- 分层存储：5-15% (长序列场景)

### 实现复杂度

高

---

## 6. 延迟释放 (Lazy Deallocation)

### 背景

当前实现中，KV cache 在对话结束时立即释放。如果用户开始新对话，需要重新分配。可以缓存已分配的 KV cache 以复用。

### 方案设计

```cpp
class llama_kv_cache_pool {
    std::vector<std::pair<void*, size_t>> free_list;

    void* allocate(size_t size) {
        // 查找合适大小的缓存
        for (auto& [ptr, sz] : free_list) {
            if (sz >= size && sz < size * 2) {
                free_list.erase(...);
                return ptr;
            }
        }

        // 没有合适的缓存，分配新的
        return ggml_aligned_alloc(size, 128);
    }

    void deallocate(void* ptr, size_t size) {
        // 放入缓存而不是立即释放
        free_list.push_back({ptr, size});
    }
};
```

### 预期收益

- 多轮对话：10-20% (减少分配/释放开销)

### 实现复杂度

中等

---

## 实现优先级

根据收益/复杂度比，推荐实现顺序：

| 优先级 | 优化方案 | 预期收益 | 复杂度 | 推荐 |
|--------|----------|---------|--------|------|
| P0 | 动态 Block Size (方案 A+B) | 5-10% | 中 | ✅ 强烈推荐 |
| P1 | 智能预取 (方案 B: 块预取) | 5-10% | 中 | ✅ 推荐 |
| P2 | NUMA 感知分配 | 5-10% | 中 | 推荐 (多 socket) |
| P3 | 延迟释放 | 10-20% | 中 | 推荐 (聊天场景) |
| P4 | 跨层块对齐 | 3-5% | 高 | 可选 |
| P5 | 压缩感知布局 | 10-30% | 高 | 可选 (高级优化) |
| P6 | 动态 Block Size (方案 C) | 5-15% | 高 | 可选 |

---

## 测试计划

每个优化实现后，应进行以下测试：

1. **正确性测试**：确保输出与基线相同
2. **性能测试**：测量 tokens/second 提升
3. **内存测试**：验证内存使用合理
4. **回归测试**：确保不影响其他功能
