#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <stdexcept>
#include <vector>

#include "block_pool.hpp"
#include "request.hpp"

namespace paged_engine {

struct SchedulerConfig {
    std::size_t max_num_batched_tokens = 512;  // Total token budget per step
    std::size_t max_num_seqs = 64;             // Max concurrent running requests
    std::size_t block_size = 16;               // Tokens stored per KV block

    void validate() const {
        if (max_num_batched_tokens == 0 || max_num_seqs == 0 || block_size == 0) {
            throw std::invalid_argument("SchedulerConfig values must be > 0");
        }
    }
};

struct ScheduledRequest {
    Request* req = nullptr;
    std::size_t num_scheduled_tokens = 0;
    bool is_prefill = false;
};

struct SchedulerOutput {
    std::vector<ScheduledRequest> scheduled_reqs;
    std::vector<std::uint64_t> preempted_req_ids;
    std::vector<std::uint64_t> finished_req_ids;
    std::size_t total_scheduled_tokens = 0;

    // Clears sizes without freeing heap memory (zero-alloc hot path)
    void clear() noexcept {
        scheduled_reqs.clear();
        preempted_req_ids.clear();
        finished_req_ids.clear();
        total_scheduled_tokens = 0;
    }
};

struct SchedulerMetrics {
    std::uint64_t total_steps = 0;
    std::uint64_t total_tokens_scheduled = 0;
    std::uint64_t total_preemptions = 0;
    std::uint64_t total_finished_reqs = 0;

    [[nodiscard]] double avg_token_utilization(std::size_t max_num_batched_tokens) const noexcept {
        if (total_steps == 0 || max_num_batched_tokens == 0) return 0.0;
        const double cap = static_cast<double>(total_steps) * static_cast<double>(max_num_batched_tokens);
        return static_cast<double>(total_tokens_scheduled) / cap;
    }
};

class Scheduler {
public:
    Scheduler(SchedulerConfig config, BlockPool& block_pool)
        : config_(config), block_pool_(block_pool) {
        config_.validate();
        // Pre-reserve output vectors once so schedule() never calls malloc
        scratch_output_.scheduled_reqs.reserve(config_.max_num_seqs);
        scratch_output_.preempted_req_ids.reserve(config_.max_num_seqs);
        scratch_output_.finished_req_ids.reserve(config_.max_num_seqs);
    }

    void add_request(std::shared_ptr<Request> req) {
        assert(req != nullptr);
        req->status = RequestStatus::Waiting;
        waiting_.push_back(std::move(req));
    }

    const SchedulerOutput& schedule() {
        scratch_output_.clear();
        std::size_t token_budget = config_.max_num_batched_tokens;
        std::size_t req_index = 0;

        // Phase 1: Schedule RUNNING requests first (finish active work sooner)
        while (req_index < running_.size() && token_budget > 0) {
            Request& req = *running_[req_index];
            const std::size_t num_new_tokens = std::min(req.num_uncomputed_tokens(), token_budget);

            if (num_new_tokens == 0) {
                ++req_index;
                continue;
            }

            const std::size_t needed_blocks = blocks_needed_for(req, num_new_tokens);
            bool ok = (block_pool_.free_count() >= needed_blocks);

            // Not enough free blocks? Evict the newest running request (LIFO)
            while (!ok) {
                if (running_.size() - 1 > req_index) {
                    preempt_at(running_.size() - 1);
                    ok = (block_pool_.free_count() >= needed_blocks);
                } else {
                    preempt_at(req_index);
                    break;
                }
            }

            if (!ok) break;

            allocate_for_request(req, needed_blocks);
            const bool is_prefill = (req.num_computed_tokens < req.prompt_tokens.size());

            scratch_output_.scheduled_reqs.push_back(ScheduledRequest{
                .req = &req,
                .num_scheduled_tokens = num_new_tokens,
                .is_prefill = is_prefill,
            });
            scratch_output_.total_scheduled_tokens += num_new_tokens;
            token_budget -= num_new_tokens;
            ++req_index;
        }

        // Phase 2: Admit WAITING requests using leftover token budget (chunked prefill)
        while (!waiting_.empty() &&
               scratch_output_.preempted_req_ids.empty() &&
               running_.size() < config_.max_num_seqs &&
               token_budget > 0) {
            Request& req = *waiting_.front();
            const std::size_t num_new_tokens = std::min(req.num_uncomputed_tokens(), token_budget);
            if (num_new_tokens == 0) break;

            const std::size_t needed_blocks = blocks_needed_for(req, num_new_tokens);
            if (block_pool_.free_count() < needed_blocks) break;

            allocate_for_request(req, needed_blocks);

            std::shared_ptr<Request> admitted = std::move(waiting_.front());
            waiting_.pop_front();
            admitted->status = RequestStatus::Running;

            const bool is_prefill = (admitted->num_computed_tokens < admitted->prompt_tokens.size());
            scratch_output_.scheduled_reqs.push_back(ScheduledRequest{
                .req = admitted.get(),
                .num_scheduled_tokens = num_new_tokens,
                .is_prefill = is_prefill,
            });
            scratch_output_.total_scheduled_tokens += num_new_tokens;
            token_budget -= num_new_tokens;

            running_.push_back(std::move(admitted));
        }

        ++metrics_.total_steps;
        metrics_.total_tokens_scheduled += scratch_output_.total_scheduled_tokens;
        return scratch_output_;
    }

    // Call after the model runs this step to advance bookmarks and retire finished requests
    void commit_step(const SchedulerOutput& output) {
        for (const ScheduledRequest& entry : output.scheduled_reqs) {
            entry.req->num_computed_tokens += entry.num_scheduled_tokens;
        }

        auto it = running_.begin();
        while (it != running_.end()) {
            Request& req = **it;
            if (req.is_finished()) {
                req.status = RequestStatus::Finished;
                free_for_request(req);
                scratch_output_.finished_req_ids.push_back(req.id);
                ++metrics_.total_finished_reqs;
                it = running_.erase(it);
            } else {
                ++it;
            }
        }
    }

    [[nodiscard]] bool has_pending_work() const noexcept { return !running_.empty() || !waiting_.empty(); }
    [[nodiscard]] const SchedulerMetrics& metrics() const noexcept { return metrics_; }

private:
    [[nodiscard]] std::size_t ceil_div_blocks(std::size_t tokens) const noexcept {
        return (tokens + config_.block_size - 1) / config_.block_size;
    }

    [[nodiscard]] std::size_t blocks_needed_for(const Request& req, std::size_t new_tokens) const noexcept {
        const std::size_t current = req.block_table.size();
        const std::size_t target = ceil_div_blocks(req.num_computed_tokens + new_tokens);
        return (target > current) ? (target - current) : 0;
    }

    void allocate_for_request(Request& req, std::size_t count) {
        for (std::size_t i = 0; i < count; ++i) {
            req.block_table.push_back(block_pool_.allocate());
        }
    }

    void free_for_request(Request& req) noexcept {
        for (BlockId id : req.block_table) {
            block_pool_.release(id);
        }
        req.block_table.clear();
    }

    void preempt_at(std::size_t index) {
        std::shared_ptr<Request> victim = std::move(running_[index]);
        running_.erase(running_.begin() + static_cast<std::ptrdiff_t>(index));

        free_for_request(*victim);
        victim->num_computed_tokens = 0;  // Re-prefill later, keeping generated output_tokens
        victim->status = RequestStatus::Waiting;

        scratch_output_.preempted_req_ids.push_back(victim->id);
        ++metrics_.total_preemptions;
        waiting_.push_front(std::move(victim));  // Resume ahead of newer arrivals
    }

    SchedulerConfig config_;
    BlockPool& block_pool_;
    std::deque<std::shared_ptr<Request>> waiting_;
    std::deque<std::shared_ptr<Request>> running_;
    SchedulerOutput scratch_output_;
    SchedulerMetrics metrics_;
};

}  // namespace paged_engine