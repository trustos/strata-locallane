#include "strata/program/message_boundary.hpp"

#include <cstdio>

int main() {
    using strata::program::message_checkpoint_boundary;
    constexpr int64_t token = 248045;
    std::vector<int64_t> ids(33100, 7);
    ids[0] = ids[12] = ids[32800] = ids[33000] = token;
    int checks = 0;
    auto check = [&](int64_t resume, int64_t turn, int64_t expected) {
        ++checks;
        return message_checkpoint_boundary(ids, resume, turn, token) == expected;
    };
    if (!check(0, 33000, 32800) || !check(22016, 33000, 32800) ||
        !check(32800, 33000, -1) || !check(33000, 33000, -1) ||
        !check(-1, 33000, -1) || !check(0, -1, -1) ||
        !check(0, 33100, -1) || !check(0, 32999, -1) ||
        !check(0, 12, -1) || !check(0, 32800, -1)) return 1;
    for (int tail : {1, 63, 64, 512, 1024, 1025, 2048}) {
        std::vector<int64_t> fixture(8192 + tail + 1, 9);
        fixture[8192] = fixture[8192 + tail] = token;
        if (message_checkpoint_boundary(fixture, 0, 8192 + tail, token) !=
            (tail <= 1024 ? 8192 : -1)) return 1;
        ++checks;
    }
    if (message_checkpoint_boundary({}, 0, 0, token) != -1 ||
        message_checkpoint_boundary(ids, 0, 33000, -1) != -1 ||
        message_checkpoint_boundary(ids, 0, 33000, token, 8192, 0) != -1 ||
        message_checkpoint_boundary(ids, 0, 33000, token, -1) != -1) return 1;
    checks += 4;
    {   // STRATA_CKPT_MSG_END: "... <|im_end|> \n <|im_start|> assistant": the checkpoint in front of <|im_end|>
        using strata::program::message_end_checkpoint;
        constexpr int64_t end = 248046, nl = 198;
        std::vector<int64_t> c(100, 7);
        c[95] = end; c[96] = nl; c[97] = token;
        std::vector<int64_t> d(c);
        d[96] = token;   // no newline after the end token
        if (message_end_checkpoint(c, 0, 97, end) != 95 || message_end_checkpoint(d, 0, 96, end) != 95 ||
            message_end_checkpoint(c, 94, 97, end) != 95 ||   // the read starts before it
            message_end_checkpoint(c, 95, 97, end) != 97 ||   // ... not past it: as it was
            message_end_checkpoint(c, 0, 97, -1) != 97 ||     // off
            message_end_checkpoint(c, 0, -1, end) != -1 ||    // no turn boundary
            message_end_checkpoint(c, 0, 50, end) != 50) return 1;   // no end token right before it
        checks += 7;
    }
    std::printf("message_boundary_test OK (%d checks)\n", checks);
}
