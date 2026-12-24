// Independent final-output checksums for scalar-alphabet-benchmark/complete-*.jsonl.
// Build with g++ -std=c++20 -O2 reference.cpp -o reference (Boost headers).
// This reproduces the recorded fixtures without timing or using any encoder kernels.
#include <algorithm>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
using u64 = std::uint64_t;
using Symbol = boost::multiprecision::uint128_t;
using Integer = boost::multiprecision::uint256_t;
using Word = std::vector<Symbol>;
constexpr unsigned n = 1u << 21;
const Integer prime = (Integer(1) << 128) - 159;

// The historical experiment used separate SplitMix64 streams for inputs
// and setup. Specify the field-element word order explicitly for portability.
struct Stream {
    u64 state;
    u64 next() {
        state += 0x9e3779b97f4a7c15ULL;
        u64 v = state;
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
        return v ^ (v >> 31);
    }
    unsigned below(u64 bound) {
        const u64 skip = (u64(0) - bound) % bound;
        u64 draw;
        do { draw = next(); } while (draw < skip);
        return static_cast<unsigned>(draw % bound);
    }
    Integer symbol() {
        for (;;) {
            const Integer high = next();
            const Integer x = (high << 64) + next();
            if (x < prime) return x;
        }
    }
};

// The last of 2 warmups and 31 measured calls has input[0] incremented
// 33 times. Evaluate f(t) directly. The last coordinate is its third difference.
Word precode(u64 seed) {
    Stream source{seed};
    Word y(n);
    for (unsigned i = 0; i < n; i += 8) {
        Integer a = source.symbol();
        const Integer b = source.symbol();
        const Integer c = source.symbol();
        const Integer d = source.symbol();
        if (i == 0) a = (a + 33) % prime;
        for (int t = 0; t <= 6; ++t) {
            const int choose2 = t * (t - 1) / 2;
            const int choose3 = t * (t - 1) * (t - 2) / 6;
            y[i+t] = Symbol((a + b*t + c*choose2 + d*choose3) % prime);
        }
        y[i+7] = Symbol(d);
    }
    return y;
}

void scan(const Word& input, Word& output, Stream& setup, unsigned q) {
    std::vector<unsigned> order(n);
    std::iota(order.begin(), order.end(), 0u);
    for (unsigned count = n; count > 1; --count)
        std::swap(order[count-1], order[setup.below(count)]);
    Integer state = input[order[0]];
    output[0] = Symbol(state);
    for (unsigned i = 1; i < n; ++i) {
        // Before reduction the integer is below (q+1)*prime < 2^140.
        const unsigned coefficient = 1 + setup.below(q);
        state = (coefficient * state + Integer(input[order[i]])) % prime;
        output[i] = Symbol(state);
    }
}

u64 checksum(const Word& x) {
    u64 digest = 0x123456789abcdef0ULL;
    for (const auto& a : x)
        digest = std::rotl(digest, 7) ^ u64(a) ^ u64(a >> 64);
    return digest;
}
} // namespace

int main() {
    Word intermediate(n), output(n);
    for (u64 seed = 20260918; seed < 20260924; ++seed) {
        const Word source = precode(seed);
        for (unsigned q : {40u, 64u, 128u, 256u, 512u, 1024u, 2048u}) {
            Stream setup{seed ^ 0x7363616e32303236ULL};
            scan(source, intermediate, setup, q);
            scan(intermediate, output, setup, q);
            std::cout << seed << ' ' << q << ' ' << checksum(output) << '\n';
        }
    }
}
