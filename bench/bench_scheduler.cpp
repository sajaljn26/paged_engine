#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <vector>

#include "block_pool.hpp"
#include "request.hpp"
#include "scheduler.hpp"

using namespace paged_engine;

// ============================================================================
// Synthetic Workload Definition (Mixed short chat + long prefill)
// ============================================================================
struct WorkloadItem {
    std::uint64_t id = 0;
    std::size_t arrival_step = 0;
    std::size_t prompt_len = 0;
    std::size_t max_new_tokens = 0;
};

struct BenchStats {
    std::string name;
    std::uint64_t total_steps = 0;
    std::uint64_t total_tokens_scheduled = 0;
    std::uint64_t total_preemptions = 0;
    std::size_t max_num_batched_tokens = 0;
    double ttft_p50 = 0.0;
    double ttft_p99 = 0.0;
    double itl_p50 = 0.0;
    double itl_p99 = 0.0;

    [[nodiscard]] double avg_util_pct() const noexcept {
        if (total_steps == 0 || max_num_batched_tokens == 0) return 0.0;
        return 100.0 * static_cast<double>(total_tokens_scheduled) /
               (static_cast<double>(total_steps) * static_cast<double>(max_num_batched_tokens));
    }
};

static double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double idx = (p / 100.0) * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(idx);
    const std::size_t hi = std::min(lo + 1, values.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return values[lo] + frac * (values[hi] - values[lo]);
}

// Generates a reproducible mixed workload:
// - 80% short interactive requests (prompt 16..64, output 8..32)
// - 20% heavy long-prefill requests (prompt 256..512, output 16..48)
static std::vector<WorkloadItem> generate_workload(std::size_t num_reqs, std::uint32_t seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> kind(0.0, 1.0);
    std::uniform_int_distribution<std::size_t> short_prompt(16, 64);
    std::uniform_int_distribution<std::size_t> short_out(8, 32);
    std::uniform_int_distribution<std::size_t> long_prompt(256, 512);
    std::uniform_int_distribution<std::size_t> long_out(16, 48);
    std::uniform_int_distribution<std::size_t> arrival_gap(0, 2);

    std::vector<WorkloadItem> items;
    items.reserve(num_reqs);
    std::size_t current_step = 0;

    for (std::size_t i = 0; i < num_reqs; ++i) {
        current_step += arrival_gap(rng);
        const bool is_long = (kind(rng) < 0.20);
        items.push_back(WorkloadItem{
            .id = static_cast<std::uint64_t>(i + 1),
            .arrival_step = current_step,
            .prompt_len = is_long ? long_prompt(rng) : short_prompt(rng),
            .max_new_tokens = is_long ? long_out(rng) : short_out(rng),
        });
    }
    return items;
}

// ============================================================================
// 1. Baseline: Naive Static Batching
//    Locks up to `max_batch_size` requests together and waits for the LONGEST
//    one to finish before admitting any new requests.
// ============================================================================
static BenchStats run_static_batching(const std::vector<WorkloadItem>& workload,
                                      std::size_t max_num_batched_tokens,
                                      std::size_t max_batch_size) {
    std::size_t next_arrival = 0;
    std::size_t step = 0;
    std::uint64_t tokens_scheduled = 0;

    struct Tracked {
        WorkloadItem meta;
        std::size_t computed = 0;
        std::size_t generated = 0;
        bool has_first_token = false;
        std::size_t last_token_step = 0;
    };

    std::vector<Tracked> waiting;
    std::vector<Tracked> active;
    std::vector<double> ttfts;
    std::vector<double> itls;

    while (next_arrival < workload.size() || !waiting.empty() || !active.empty()) {
        while (next_arrival < workload.size() && workload[next_arrival].arrival_step <= step) {
            waiting.push_back(Tracked{.meta = workload[next_arrival++]});
        }

        // Only admit a new batch when the ENTIRE previous batch is completely done
        if (active.empty() && !waiting.empty()) {
            const std::size_t take = std::min(max_batch_size, waiting.size());
            active.insert(active.end(), waiting.begin(), waiting.begin() + static_cast<std::ptrdiff_t>(take));
            waiting.erase(waiting.begin(), waiting.begin() + static_cast<std::ptrdiff_t>(take));
        }

        std::size_t step_budget = max_num_batched_tokens;
        bool any_remaining = false;

        for (auto& t : active) {
            if (t.generated >= t.meta.max_new_tokens) continue;  // idle bubble slot!
            any_remaining = true;

            const std::size_t total = t.meta.prompt_len + t.generated;
            const std::size_t remaining = (total > t.computed) ? (total - t.computed) : 0;
            const std::size_t sched = std::min(remaining, step_budget);
            if (sched == 0) continue;

            t.computed += sched;
            step_budget -= sched;
            tokens_scheduled += sched;

            if (t.computed >= t.meta.prompt_len && t.generated < t.meta.max_new_tokens) {
                t.generated += 1;
                if (!t.has_first_token) {
                    ttfts.push_back(static_cast<double>(step + 1 - t.meta.arrival_step));
                    t.has_first_token = true;
                } else {
                    itls.push_back(static_cast<double>(step + 1 - t.last_token_step));
                }
                t.last_token_step = step + 1;
            }
        }

        if (!any_remaining && !active.empty()) {
            active.clear();
        }
        ++step;
    }

    return BenchStats{
        .name = "Static Batching (Baseline)",
        .total_steps = step,
        .total_tokens_scheduled = tokens_scheduled,
        .total_preemptions = 0,
        .max_num_batched_tokens = max_num_batched_tokens,
        .ttft_p50 = percentile(ttfts, 50.0),
        .ttft_p99 = percentile(ttfts, 99.0),
        .itl_p50 = percentile(itls, 50.0),
        .itl_p99 = percentile(itls, 99.0),
    };
}

// ============================================================================
// 2. Your Engine: Continuous Batching + Chunked Prefill + Paged KV Pool
// ============================================================================
static BenchStats run_paged_engine(const std::vector<WorkloadItem>& workload,
                                   std::size_t num_blocks,
                                   std::size_t block_size,
                                   std::size_t max_num_batched_tokens,
                                   std::size_t max_num_seqs) {
    BlockPool pool(num_blocks);
    Scheduler sched({.max_num_batched_tokens = max_num_batched_tokens,
                     .max_num_seqs = max_num_seqs,
                     .block_size = block_size},
                    pool);

    std::size_t next_arrival = 0;
    std::size_t step = 0;

    std::vector<std::size_t> arrival_step(workload.size() + 1, 0);
    std::vector<bool> has_first(workload.size() + 1, false);
    std::vector<std::size_t> last_step(workload.size() + 1, 0);
    std::vector<double> ttfts;
    std::vector<double> itls;

    while (next_arrival < workload.size() || sched.has_pending_work()) {
        while (next_arrival < workload.size() && workload[next_arrival].arrival_step <= step) {
            const auto& item = workload[next_arrival++];
            arrival_step[item.id] = item.arrival_step;
            sched.add_request(std::make_shared<Request>(
                item.id, std::vector<TokenId>(item.prompt_len, 1), item.max_new_tokens));
        }

        const SchedulerOutput& out = sched.schedule();
        for (const auto& entry : out.scheduled_reqs) {
            const std::size_t after = entry.req->num_computed_tokens + entry.num_scheduled_tokens;
            if (after >= entry.req->prompt_tokens.size() && !entry.req->is_finished()) {
                entry.req->output_tokens.push_back(42);
                const auto id = entry.req->id;
                if (!has_first[id]) {
                    ttfts.push_back(static_cast<double>(step + 1 - arrival_step[id]));
                    has_first[id] = true;
                } else {
                    itls.push_back(static_cast<double>(step + 1 - last_step[id]));
                }
                last_step[id] = step + 1;
            }
        }
        sched.commit_step(out);
        ++step;
    }

    return BenchStats{
        .name = "paged-engine (Cont. + Chunked)",
        .total_steps = sched.metrics().total_steps,
        .total_tokens_scheduled = sched.metrics().total_tokens_scheduled,
        .total_preemptions = sched.metrics().total_preemptions,
        .max_num_batched_tokens = max_num_batched_tokens,
        .ttft_p50 = percentile(ttfts, 50.0),
        .ttft_p99 = percentile(ttfts, 99.0),
        .itl_p50 = percentile(itls, 50.0),
        .itl_p99 = percentile(itls, 99.0),
    };
}

static void print_row(const BenchStats& s) {
    std::cout << std::left << std::setw(32) << s.name
              << std::right << std::setw(8) << s.total_steps
              << std::setw(10) << std::fixed << std::setprecision(1) << s.avg_util_pct() << "%"
              << std::setw(9) << std::setprecision(1) << s.ttft_p50
              << std::setw(9) << s.ttft_p99
              << std::setw(9) << s.itl_p50
              << std::setw(9) << s.itl_p99
              << std::setw(10) << s.total_preemptions
              << "\n";
}

int main() {
    const auto workload = generate_workload(/*num_reqs=*/200, /*seed=*/42);
    constexpr std::size_t kMaxBatchedTokens = 256;
    constexpr std::size_t kMaxSeqs = 16;
    constexpr std::size_t kBlockSize = 16;
    constexpr std::size_t kNumBlocks = 512;

    const auto baseline = run_static_batching(workload, kMaxBatchedTokens, kMaxSeqs);
    const auto engine = run_paged_engine(workload, kNumBlocks, kBlockSize, kMaxBatchedTokens, kMaxSeqs);

    std::cout << "\n=== paged-engine Benchmark (200 mixed requests, budget="
              << kMaxBatchedTokens << " tok/step, max_seqs=" << kMaxSeqs << ") ===\n\n";
    std::cout << std::left << std::setw(32) << "Scheduler"
              << std::right << std::setw(8) << "Steps"
              << std::setw(11) << "Tok Util"
              << std::setw(9) << "TTFTp50"
              << std::setw(9) << "TTFTp99"
              << std::setw(9) << "ITLp50"
              << std::setw(9) << "ITLp99"
              << std::setw(10) << "Preempts"
              << "\n"
              << std::string(97, '-') << "\n";

    print_row(baseline);
    print_row(engine);

    const double speedup = static_cast<double>(baseline.total_steps) /
                           static_cast<double>(engine.total_steps);
    std::cout << "\nThroughput speedup: " << std::fixed << std::setprecision(2) << speedup << "x fewer steps\n";
    return 0;
}