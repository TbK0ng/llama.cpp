KV cache 优化（优先做“内存布局 + 分配策略 + 对齐”）
llama.cpp/ggml 的 KV cache 主要在 llama_kv_cache（新版可能是统一 cache 管理结构）里分配管理。你要达到的目标是：

让 KV 更连续、更对齐、更少跨页
减少随机访问导致的 dTLB/LLC miss
在 decode（单 token）阶段收益最大

下面给你一个“落地型”的实现路线（按收益/风险排序）：

A1）把 KV cache 分配为“大块连续 + 2MB 对齐”，减少页表开销
思路：不用改变算子逻辑，先把 KV 的底层缓冲区从碎片化/多块分配，改为“单一大块”，并做 2MB 对齐（利于 THP/大页映射概率、也更利于 TLB）。
实现步骤：

在 KV cache 初始化时（分配 K、V 的 backing buffer），改用：


posix_memalign(&ptr, 2*1024*1024, total_bytes)
或 aligned_alloc(2*1024*1024, round_up(total_bytes, 2MB))


申请后可选：


madvise(ptr, total_bytes, MADV_HUGEPAGE)（若内核支持）
mlock(ptr, total_bytes)（需要提高 memlock 限制，且可能不稳定）

代码定位建议（不同版本略有差异）：
在 llama.cpp/src/llama-kv-cache.* 或 llama.cpp/src/llama.cpp 中搜索：

kv_cache_init
llama_kv_cache
ggml_backend_alloc_ctx_tensors / ggml_backend_buffer_alloc
ggml_aligned_malloc（ggml 自己也有对齐分配）

如果当前版本 KV 走 ggml backend buffer，你可以在 CPU backend 的 buffer 分配路径里统一做 2MB 对齐（更通用）。

A2）KV cache 分块（chunk）/环形布局：提升空间局部性 + 减少热点跨页
思路：decode 是按 token 递增写 KV，读取是按 head/层访问。若布局导致同一时间访问的数据分散在很多页，会打爆 dTLB。
落地方式是：把 KV 组织成按 (layer, head) 分块，让 decode 访问集中在更少页面中。
可行的折中实现（推荐）：
不大改 ggml 算子，只改 KV 的“token 维度”存储顺序（或按 block 进行 token 索引映射）。

原本 token 维是线性增长：t = 0..T-1
改成 block：block_id = t / B, offset = t % B
KV 内存按 block_id 聚集，block 大小 B 选能对齐到 2MB/1MB 的量（例如 256 或 512 tokens，视 hidden size）

实现要点：

增加一个 kv_index(t) 映射函数：逻辑 token → 物理 offset
写入 KV 时用映射后的 offset
读取历史 KV 时同样映射（注意：会影响 attention 的 K/V gather 访问）

风险：你会触及 attention 的读路径，改动更大，但收益也更可观。

A3）预取（prefetch）与写合并：面向 decode 的微优化
思路：decode 阶段访问模式相对稳定，可以对下一层/下一 head 的 KV 地址做 __builtin_prefetch。
收益不一定稳定，但改动小可试。

在 K/V 读取循环前 prefetch 下一块
对齐到 cache line（64B）并减少 unaligned load