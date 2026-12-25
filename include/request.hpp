#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "block_pool.hpp"

namespace paged_engine {

// Where is this user's request right now?
enum class RequestStatus : std::uint8_t {
    Waiting = 0,   // Sitting in the queue, hasn't started or was paused (preempted)
    Running = 1,   // Currently being processed by the model
    Finished = 2,  // Done generating (hit max_new_tokens or EOS)
};

using TokenId = std::int32_t;

struct Request {
    std::uint64_t id = 0;
    RequestStatus status = RequestStatus::Waiting;

    std::vector<TokenId> prompt_tokens;
    std::vector<TokenId> output_tokens;

    // Logical-to-physical page table: maps logical block index -> physical BlockId
    std::vector<BlockId> block_table;

    // Bookmark: how many tokens already have their KV cache computed
    std::size_t num_computed_tokens = 0;

    // Stop conditions
    std::size_t max_new_tokens = 16;
    bool hit_eos = false;

    Request(std::uint64_t req_id, std::vector<TokenId> prompt, std::size_t max_new)
        : id(req_id), prompt_tokens(std::move(prompt)), max_new_tokens(max_new) {
        output_tokens.reserve(max_new);  // Pre-allocate once so decoding never calls malloc
    }

    // Total tokens belonging to this request so far
    [[nodiscard]] std::size_t total_tokens() const noexcept {
        return prompt_tokens.size() + output_tokens.size();
    }

    // How many tokens still need to be run through the model
    [[nodiscard]] std::size_t num_uncomputed_tokens() const noexcept {
        const std::size_t total = total_tokens();
        return (total > num_computed_tokens) ? (total - num_computed_tokens) : 0;
    }

    // Should we stop generating for this request?
    [[nodiscard]] bool is_finished() const noexcept {
        return hit_eos || output_tokens.size() >= max_new_tokens;
    }
};

}  // namespace paged_engine