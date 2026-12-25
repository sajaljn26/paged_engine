#include <cassert>
#include <iostream>
#include <memory>
#include <vector>

#include "block_pool.hpp"
#include "request.hpp"
#include "scheduler.hpp"

using namespace paged_engine;

static void simulate_forward_and_commit(Scheduler& sched, const SchedulerOutput& out) {
    for (const auto& entry : out.scheduled_reqs) {
        const std::size_t after_step = entry.req->num_computed_tokens + entry.num_scheduled_tokens;
        if (after_step >= entry.req->prompt_tokens.size() && !entry.req->is_finished()) {
            entry.req->output_tokens.push_back(42);
        }
    }
    sched.commit_step(out);
}

int main() {
    // 1. Chunked Prefill Test
    {
        BlockPool pool(32);
        Scheduler sched({.max_num_batched_tokens = 6, .max_num_seqs = 4, .block_size = 4}, pool);

        auto r1 = std::make_shared<Request>(1, std::vector<TokenId>(10, 1), 2);
        sched.add_request(r1);

        const auto& out1 = sched.schedule();
        assert(out1.scheduled_reqs.size() == 1);
        assert(out1.scheduled_reqs[0].num_scheduled_tokens == 6);  // chunk 1: 6/10
        assert(out1.scheduled_reqs[0].is_prefill);
        simulate_forward_and_commit(sched, out1);

        const auto& out2 = sched.schedule();
        assert(out2.scheduled_reqs[0].num_scheduled_tokens == 4);  // chunk 2: 4/10
        simulate_forward_and_commit(sched, out2);

        while (sched.has_pending_work()) {
            const auto& out = sched.schedule();
            simulate_forward_and_commit(sched, out);
        }
        assert(pool.free_count() == pool.capacity());
        std::cout << "[PASS] Chunked prefill works!\n";
    }

    // 2. Preemption & Recomputation Test (tight pool forces eviction)
    {
        BlockPool pool(4);
        Scheduler sched({.max_num_batched_tokens = 16, .max_num_seqs = 4, .block_size = 4}, pool);

        auto r1 = std::make_shared<Request>(1, std::vector<TokenId>(8, 1), 3);
        auto r2 = std::make_shared<Request>(2, std::vector<TokenId>(8, 2), 3);
        sched.add_request(r1);
        sched.add_request(r2);

        while (sched.has_pending_work()) {
            const auto& out = sched.schedule();
            simulate_forward_and_commit(sched, out);
        }

        assert(sched.metrics().total_preemptions > 0);
        assert(sched.metrics().total_finished_reqs == 2);
        assert(pool.free_count() == pool.capacity());
        std::cout << "[PASS] Preemption & recomputation ("
                  << sched.metrics().total_preemptions << " preemptions, "
                  << "avg token util=" << sched.metrics().avg_token_utilization(16) << ")\n";
    }

    return 0;
}