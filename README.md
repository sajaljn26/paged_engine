# paged-engine

A zero-dependency, pure C++20 **LLM serving control plane** implementing PagedAttention-style block management (`BlockPool` with reference counting & lazy Copy-on-Write), zero-allocation request state (`Request`), and a continuous batching + chunked prefill `Scheduler` with LIFO preemption.

Decoupled from model execution: `paged-engine` manages **integers and state transitions only** (zero floats, zero tensor math). It plugs directly into [`cpuinfer`](https://github.com/sajaljn26/cpuinfer) as the execution data plane for real **Qwen3-0.6B (`Q8_0`)** inference.

## Architecture

| File | Responsibility |
| :--- | :--- |
| `include/block_pool.hpp` | O(1) free-list allocator (`free_list_`), `ref_counts_`, `retain()`, `release()`, and `cow_if_shared()` returning `CowResult` |
| `include/request.hpp` | `Request` state machine (`Waiting` / `Running` / `Finished`), `block_table`, `num_computed_tokens` cursor, and pre-reserved `output_tokens` (zero-malloc decode) |
| `include/scheduler.hpp` | Continuous batching & chunked prefill `Scheduler` with LIFO preemption, zero-alloc `scratch_output_`, and `SchedulerMetrics` |

## Control Plane vs. Data Plane

| Layer | Repository | Responsibility |
| :--- | :--- | :--- |
| **Control Plane** | `paged-engine` (this repo) | Owns `BlockId`, `free_list_`, `ref_counts_`, `Request`, and `Scheduler`. Called only on state transitions (`allocate`, `retain`, `cow_if_shared`, `release`). |
| **Data Plane** | [`cpuinfer`](https://github.com/sajaljn26/cpuinfer) | Owns `Q8_0` weights (~639 MB), 28-layer `Qwen3-0.6B` math, and raw `k_pool_` / `v_pool_` float arrays. |

## End-to-End Integration with `cpuinfer` (Qwen3-0.6B)

`paged-engine` headers are compiled directly into `cpuinfer` via `-I..\paged-engine\include` with no IPC or shared library overhead.

### 1. Continuous Batching & Chunked Prefill (`scheduled_serve.cpp`)

`paged_engine::Scheduler` drives `Qwen3-0.6B` with `max_num_batched_tokens = 4`, `block_size = 4`, `num_blocks = 12`:

```text
step 0: [req=1 prefill n=4]                       (free=11)
step 1: [req=1 prefill n=1] [req=2 prefill n=3]   (free=9)
step 2: [req=1 decode  n=1] [req=2 prefill n=2]   (free=8)
step 3: [req=1 decode  n=1] [req=2 decode  n=1]   (free=8)
step 4: [req=1 decode  n=1] [req=2 decode  n=1]   (free=10)
step 5: [req=2 decode  n=1]                       (free=12)