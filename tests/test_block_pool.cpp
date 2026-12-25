#include <cassert>
#include <iostream>
#include "block_pool.hpp"

int main() {
    paged_engine::BlockPool pool(4);
    assert(pool.free_count() == 4);

    // 1. Allocate b0 (ref_count = 1)
    auto b0 = pool.allocate();
    assert(pool.ref_count(b0) == 1);
    assert(pool.free_count() == 3);

    // 2. Writing to a private block does NOT copy
    auto c1 = pool.cow_if_shared(b0);
    assert(c1.copied == false && c1.block_id == b0);

    // 3. Share b0 with a second request (ref_count = 2)
    pool.retain(b0);
    assert(pool.ref_count(b0) == 2);

    // 4. Writing to a shared block triggers CoW
    auto c2 = pool.cow_if_shared(b0);
    assert(c2.copied == true);
    assert(c2.old_block_id == b0);
    assert(c2.block_id != b0);
    assert(pool.ref_count(b0) == 1);
    assert(pool.ref_count(c2.block_id) == 1);
    assert(pool.free_count() == 2);

    // 5. Release both -> zero leaks
    pool.release(b0);
    pool.release(c2.block_id);
    assert(pool.free_count() == 4);

    std::cout << "[PASS] BlockPool ref_count & Copy-on-Write work!\n";
    return 0;
}