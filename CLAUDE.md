# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

IMPORTANT: Ensure you've thoroughly reviewed the [AGENTS.md](AGENTS.md) file before beginning any work.
## using platform: linux
## Build Commands

### Basic Build
```bash
cmake -B build
cmake --build build --config Release
```

### Build with Backend Support
```bash
# CUDA
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release

# Metal (macOS, enabled by default)
cmake -B build
cmake --build build --config Release

# Vulkan
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release

# BLAS (OpenBLAS)
cmake -B build -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS
cmake --build build --config Release
```

### Running Tests
```bash
# Run all tests
ctest --test-dir build --output-on-failure

# Run specific test
ctest --test-dir build -R test-tokenizer-0-llama-spm

# Run tests with verbose output
ctest --test-dir build --verbose
```

### Running CI Locally
Before publishing changes, execute the full CI locally:
```bash
mkdir tmp
bash ./ci/run.sh ./tmp/results ./tmp/mnt

# With CUDA support
GG_BUILD_CUDA=1 bash ./ci/run.sh ./tmp/results ./tmp/mnt
```

### Common Development Tools
```bash
# Quantize a model
./build/bin/llama-quantize model.gguf model-q4_0.gguf q4_0

# Run inference
./build/bin/llama-cli -m model.gguf -p "Your prompt here"

# Benchmark performance
./build/bin/llama-bench -m model.gguf

# Start HTTP server
./build/bin/llama-server -m model.gguf --port 8080
```

## Architecture Overview

### Layered Architecture
The codebase follows a layered design pattern:
- **Application Layer**: CLI tools, server, examples (`tools/`, `examples/`)
- **Library Layer**: `libllama` - main C API (`src/`, `include/llama.h`)
- **Tensor Layer**: GGML - tensor operations library (`ggml/`)
- **Backend Layer**: Hardware-specific implementations (CPU, CUDA, Metal, Vulkan, etc.)

### Core Library Structure (libllama)

Located in `src/`, the main library consists of:

**Core Files:**
- `llama.cpp` - Main library implementation
- `llama-model.h/cpp` - Model loading and management
- `llama-context.h/cpp` - Inference context creation and management
- `llama-impl.h` - Internal implementation details

**Key Subsystems:**
- `llama-memory.cpp` - Memory management
- `llama-mmap.cpp` - Memory-mapped file I/O
- `llama-kv-cache.cpp` - Key-Value cache for attention layers
- `llama-quant.cpp` - Model quantization
- `llama-sampling.cpp` - Token sampling strategies
- `llama-vocab.cpp` - Vocabulary/tokenizer management
- `llama-model-loader.cpp` - GGUF model loading
- `llama-grammar.cpp` - Grammar-based constrained generation

**Model Implementations:**
Each model type has its own implementation in `src/models/[model-name].cpp`:
- `llama.cpp` - LLaMA models
- `gemma.cpp` - Google Gemma
- `deepseek.cpp` - DeepSeek
- `falcon.cpp` - Falcon
- `chatglm.cpp` - ChatGLM
- And 50+ other model types

### GGML Integration

GGML is the tensor operations library that llama.cpp depends on (as a submodule at `ggml/`):

**Key Headers:**
- `ggml/include/ggml.h` - Core tensor definitions and operations
- `ggml/include/ggml-backend.h` - Backend abstraction layer

**Backend Architecture:**
- `ggml/src/ggml-cpu/` - CPU backend with optimizations (AVX, AVX2, AVX512, NEON, etc.)
- `ggml/src/ggml-cuda/` - NVIDIA GPU backend
- `ggml/src/ggml-metal/` - Apple Metal backend
- `ggml/src/ggml-vulkan/` - Vulkan backend
- `ggml/src/ggml-hip/` - AMD GPU (ROCm) backend
- `ggml/src/ggml-sycl/` - Intel GPU backend

Each backend implements optimized tensor operations for its target hardware.

### Build System

**Key CMake Files:**
- `CMakeLists.txt` - Root configuration with top-level options
- `src/CMakeLists.txt` - Main library target definition
- `ggml/CMakeLists.txt` - GGML library configuration

**Important Build Options:**
- `LLAMA_BUILD_TESTS` - Enable test suite
- `LLAMA_BUILD_TOOLS` - Build command-line tools
- `LLAMA_BUILD_SERVER` - Build HTTP server
- `LLAMA_BUILD_EXAMPLES` - Build example programs
- `GGML_CUDA`, `GGML_METAL`, `GGML_VULKAN`, etc. - Backend-specific options

**Binary Outputs:**
Built executables are placed in `build/bin/` (platform-dependent path).

## Important Architectural Patterns

### Matrix Multiplication Convention
GGML uses unconventional matrix multiplication:
```cpp
C = ggml_mul_mat(ctx, A, B)  // means C^T = A * B^T, or equivalently C = B * A^T
```
Tensors store data in row-major order. Dimension 0 = columns, 1 = rows, 2 = matrices.

### Model Plugin Architecture
New model types can be added by:
1. Creating a new file in `src/models/[model-name].cpp`
2. Implementing the model-specific layer types and attention mechanisms
3. Registering the model in the model factory

### Backend Selection
At runtime, backends can be selected via:
- Command line: `--device cuda`, `--device metal`, `--device none`
- Environment variables: `CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`
- Compile-time options: `-DGGML_CUDA=ON`

### Quantization
Multiple quantization schemes are supported for different performance/accuracy tradeoffs:
- Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 - Various integer quantizations
- QK_8_0, QK_4_0, QK_4_1 - KV cache quantization
- IQ matrix quantization via `tools/imatrix`

## Development Guidelines

### AI Usage Policy (from AGENTS.md)
This project does **not** accept pull requests that are fully or predominantly AI-generated. AI tools may only be used in an assistive capacity. If AI is used:
1. Explicitly disclose the manner in which AI was employed
2. Perform a comprehensive manual review before submitting
3. Be prepared to explain every line of code when asked
4. Using AI to respond to human reviewers is strictly prohibited

### Code Style
- Use `snake_case` for function, variable, and type names
- Use 4 spaces for indentation
- Avoid fancy modern STL constructs; use basic `for` loops
- Avoid templates; keep it simple
- Vertical alignment for readability
- Clean up trailing whitespace
- Use sized integer types (`int32_t`, `size_t`) in public API
- Declare structs with `struct foo {}` (not typedef)
- Omit optional `struct` and `enum` keywords in C++ code

### Naming Conventions
- Pattern: `<class>_<method>` with `<method>` being `<action>_<noun>`
- Enum values: Upper case with enum name prefix (e.g., `LLAMA_VOCAB_TYPE_SPM`)
- Use `_t` suffix for opaque types
- Filenames: lowercase with dashes (C/C++), underscores (Python)

### Adding New Models
1. Focus on **CPU support only** in the initial PR
2. Add backend support (CUDA, etc.) in follow-up PRs
3. See `docs/development/HOWTO-add-model.md` for instructions

### Testing Changes
Before submitting PRs:
- Run full CI locally using `ci/run.sh`
- Verify perplexity and performance are not negatively affected
- If modifying ggml operators, run `test-backend-ops`
- Use `llama-perplexity` and `llama-bench` for validation

### GGML Familiarity
If unfamiliar with GGML tensor operations, review examples in the [ggml repository](https://github.com/ggml-org/ggml/tree/master/examples):
- `simple` - Bare minimum GGML usage
- `gpt-2` - Minimal language model inference
- `mnist` - Training and evaluation example

## Common File Locations

| Purpose | Location |
|---------|----------|
| Public API | `include/llama.h` |
| Main implementation | `src/llama.cpp` |
| Model implementations | `src/models/*.cpp` |
| GGUF format handling | `src/llama-model.cpp` |
| CLI tool | `tools/cli/` |
| HTTP server | `tools/server/` |
| Quantization tool | `tools/quantize/` |
| Benchmarks | `tools/llama-bench/` |
| Test suite | `tests/` |
| GGML library | `ggml/` |
| Common utilities | `common/` |
