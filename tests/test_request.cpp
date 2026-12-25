#include <cassert>
#include <iostream>
#include "request.hpp"

int main() {
    paged_engine::Request req(/*id=*/1, /*prompt=*/{10, 20, 30, 40}, /*max_new=*/2);

    assert(req.status == paged_engine::RequestStatus::Waiting);
    assert(req.total_tokens() == 4);
    assert(req.num_uncomputed_tokens() == 4);
    assert(!req.is_finished());

    // Pretend we computed all 4 prompt tokens (prefill done)
    req.num_computed_tokens = 4;
    assert(req.num_uncomputed_tokens() == 0);

    // Emit 2 decode tokens
    req.output_tokens.push_back(99);
    assert(req.num_uncomputed_tokens() == 1);
    assert(!req.is_finished());

    req.num_computed_tokens = 5;
    req.output_tokens.push_back(100);
    assert(req.is_finished());

    std::cout << "[PASS] Request state machine works!\n";
    return 0;
}