#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace paged_engine {

using BlockId = std::uint32_t;
inline constexpr BlockId kInvalidBlockId = UINT32_MAX;

// Returned by cow_if_shared() so the execution engine knows whether to copy KV data.
struct CowResult {
    BlockId block_id = kInvalidBlockId;      // The private block the caller should now use
    bool copied = false;                     // True -> copy KV bytes from old_block_id -> block_id
    BlockId old_block_id = kInvalidBlockId;  // Source block if copied == true
};

class BlockPool {
public:
    explicit BlockPool(std::size_t num_blocks)
        : num_blocks_(num_blocks), ref_counts_(num_blocks, 0) {
        if (num_blocks == 0) {
            throw std::invalid_argument("num_blocks must be > 0");
        }
        free_list_.reserve(num_blocks);

        // Push in reverse so block 0 is handed out first (LIFO warm-up locality)
        for (std::size_t i = num_blocks; i > 0; --i) {
            free_list_.push_back(static_cast<BlockId>(i - 1));
        }
    }

    // O(1): hand out one free block with ref_count = 1
    [[nodiscard]] BlockId allocate() {
        assert(!free_list_.empty() && "Out of blocks!");
        const BlockId id = free_list_.back();
        free_list_.pop_back();
        ref_counts_[id] = 1;
        return id;
    }

    // O(1): share an existing allocated block with another request
    void retain(BlockId id) noexcept {
        assert(id < num_blocks_ && ref_counts_[id] > 0 && "Cannot retain free/invalid block");
        ++ref_counts_[id];
    }

    // O(1): drop one owner; only recycle to free_list_ when the last owner drops it
    void release(BlockId id) noexcept {
        assert(id < num_blocks_ && ref_counts_[id] > 0 && "Double-free or invalid block");
        if (--ref_counts_[id] == 0) {
            free_list_.push_back(id);
        }
    }

    // O(1): Copy-on-Write guard before mutating a block
    [[nodiscard]] CowResult cow_if_shared(BlockId id) {
        assert(id < num_blocks_ && ref_counts_[id] > 0 && "Invalid block for CoW");
        if (ref_counts_[id] == 1) {
            // Already private — mutate in place with zero copy
            return CowResult{.block_id = id, .copied = false, .old_block_id = kInvalidBlockId};
        }
        // Shared — allocate a private block and drop our reference to the old one
        const BlockId new_id = allocate();
        release(id);
        return CowResult{.block_id = new_id, .copied = true, .old_block_id = id};
    }

    [[nodiscard]] std::uint32_t ref_count(BlockId id) const noexcept {
        assert(id < num_blocks_);
        return ref_counts_[id];
    }

    [[nodiscard]] std::size_t free_count() const noexcept { return free_list_.size(); }
    [[nodiscard]] std::size_t capacity() const noexcept { return num_blocks_; }

private:
    std::size_t num_blocks_;
    std::vector<std::uint32_t> ref_counts_;  // Flat array indexed directly by BlockId
    std::vector<BlockId> free_list_;
};

}  // namespace paged_engine