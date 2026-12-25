# paged-engine

A zero-allocation C++20 LLM inference serving control plane implementing PagedAttention-style KV-cache management, Copy-on-Write (CoW) reference counting, continuous batching, chunked prefill, and LIFO preemption.

Built from scratch with zero external dependencies to study and benchmark core inference-engine scheduling mechanics.

## Benchmark Results

**Workload:** 200 deterministic mixed requests (`seed = 42`) — 80% short interactive requests (prompt 16–64, output 8–32) and 20% heavy long-prefill requests (prompt 256–512, output 16–48).  
**Config:** `max_num_batched_tokens = 256`, `max_num_seqs = 16`, `block_size = 16`, `num_blocks = 512`.  
**Environment:** Windows 11, 8 GB RAM, `g++ 16.2.0 -std=c++20 -O2`.

| Scheduler | Steps | Tok Util | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 | Preempts |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static Batching (Baseline) | 635 | 16.7% | 227.0 | 394.0 | 1.0 | 1.0 | 0 |
| **paged-engine (Cont. + Chunked)** | **313** | **34.0%** | **41.0** | **67.0** | **1.0** | **1.0** | **0** |

* **2.03x** fewer scheduling steps (throughput speedup)
* **2.04x** higher average token-budget utilization (`16.7% → 34.0%`)
* **5.5x** lower TTFT p50 (`227.0 → 41.0` steps)
* **5.9x** lower TTFT p99 (`394.0 → 67.0` steps)

> **Honest limitation:** Latency is measured in simulated scheduler iterations, not GPU wall-clock milliseconds. On real GPU hardware, a step packed with a large prefill chunk takes longer than a decode-only step, so ITL p99 depends on tuning `max_num_batched_tokens`.

## Architecture

| File | Responsibility |
| :--- | :--- |
| `include/block_pool.hpp` | $O(1)$ slab/free-list KV block allocator with flat `ref_counts_` array and Copy-on-Write (`cow_if_shared`) |
| `include/request.hpp` | Request state machine (`Waiting` / `Running` / `Finished`), logical-to-physical `block_table`, and unified `num_computed_tokens` cursor |
| `include/scheduler.hpp` | Continuous batching loop: prioritizes `running_`, refills leftover token budget from `waiting_` via chunked prefill, and evicts LIFO on block exhaustion |
| `bench/bench_scheduler.cpp` | Reproducible harness comparing `paged-engine` against naive static batching |
| `tests/` | Unit tests for `BlockPool` CoW/ref-counting, `Request`, chunked prefill, and preemption |

## Quickstart

Compile and run with any C++20 compiler (tested with MSYS2 `g++ 16.2.0` on Windows PowerShell):

```powershell
# Unit tests
g++ -std=c++20 -Wall -Wextra -Wpedantic -O2 -Iinclude tests/test_block_pool.cpp -o test_block_pool.exe
.\test_block_pool.exe

g++ -std=c++20 -Wall -Wextra -Wpedantic -O2 -Iinclude tests/test_request.cpp -o test_request.exe
.\test_request.exe

g++ -std=c++20 -Wall -Wextra -Wpedantic -O2 -Iinclude tests/test_scheduler.cpp -o test_scheduler.exe
.\test_scheduler.exe

# Benchmark
g++ -std=c++20 -Wall -Wextra -Wpedantic -O2 -Iinclude bench/bench_scheduler.cpp -o bench_scheduler.exe
.\bench_scheduler.exe