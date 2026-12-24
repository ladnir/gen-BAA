// Matched forward encoders over F_(2^128-159). Reproducible timing fixtures only.
#include <algorithm>
#include <array>
#include <bit>
#include <boost/multiprecision/cpp_int.hpp>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using F = unsigned __int128;
using Big = boost::multiprecision::uint256_t;
constexpr F P = F(0) - 159;
constexpr u32 N = 1 << 21;
constexpr unsigned samples = 31;
constexpr unsigned batch = 16, lead = 256;

// body + top * 2^128. A prefix of N folded products has top <= 160*N.
// Small products use top <= 4*2^16.
struct Wide {
    F body;
    u64 top;
    Wide operator+(Wide b) const {
        F s;
        const bool carry = __builtin_add_overflow(body,b.body,&s);
        return {s, top + b.top + carry};
    }
    F reduced() const {
        // body + 159*top < 2p. Bias by 159 so overflow tests >= p.
        const u64 bias = (top + 1) * 159;
        F r;
        const bool carry = __builtin_add_overflow(body,F(bias),&r);
        return r - (159 & (u64(carry)-1));
    }
};

inline Wide limbs(F lo, F hi) {
    hi += lo >> 64;
    return {(hi << 64) | u64(lo), u64(hi >> 64)};
}

// Four 64-by-64 partial products, then fold the high half by 159.
inline Wide scaled(F x, F d) {
    const F ll = F(u64(x))*u64(d), lh = F(u64(x))*(d >> 64);
    const F hl = (x >> 64)*u64(d), hh = (x >> 64)*(d >> 64);
    const F mid = (ll >> 64) + u64(lh) + u64(hl);
    const F high = hh + (hl >> 64) + (lh >> 64) + (mid >> 64);
    return limbs(u64(ll) + F(159)*u64(high), u64(mid) + 159*(high >> 64));
}

// Four blocks at a time. Each local value is a sum of fewer than 2^14
// inputs counting multiplicity, so 43-bit limbs can defer all carries.
using Lane = u64 __attribute__((vector_size(32)));
struct Local {
    Lane lo, mid, hi;
    static constexpr u64 mask = (u64(1)<<43)-1;
    static Local load(const F* p) {
        Lane a, b;
        for (unsigned k=0; k<4; ++k) {
            a[k]=u64(p[k*8]);
            b[k]=p[k*8]>>64;
        }
        return {a&mask, ((a>>43)|(b<<21))&mask, b>>22};
    }
    Local operator+(Local t) const { return {lo+t.lo,mid+t.mid,hi+t.hi}; }
    void store(F* p) const {
        const Lane m=mid+(lo>>43), h=hi+(m>>43);
        const Lane a=(lo&mask)|(m<<43), b=((m&mask)>>21)|(h<<22);
        // As in Wide::reduced. True vector comparisons yield all-one masks.
        const Lane x=a+((h>>42)+1)*159, y=b-Lane(x<a);
        const Lane correction=(~Lane(y<b)) & 159;
        const Lane l=x-correction, u=y+Lane(x<correction);
        for (unsigned k=0; k<4; ++k) p[k*16]=F(l[k])|(F(u[k])<<64);
    }
};

template<bool Subset>
void local(const F* input, F* output, u32 n) {
    for (u32 i = 0; i < n; i += 64) {
        Local v[8];
        for (unsigned j = 0; j < 8; ++j) v[j] = Local::load(input+i/2+j);
        F* out = output + i;
        if constexpr (Subset) {
            for (unsigned k=0; k<4; ++k) std::copy_n(input+i/2+8*k,8,out+16*k);
            const Local t1=v[0]+v[1], t2=v[0]+v[2], t3=v[0]+v[3];
            const Local r=v[1]+v[3], s=v[5]+v[7], y1=t2+(v[4]+v[6]);
            (y1+(r+s)).store(out+8);
            y1.store(out+9);
            (t1+(v[4]+v[5])).store(out+10);
            (t3+(v[4]+v[7])).store(out+11);
            (t2+r).store(out+12);
            (t2+s).store(out+13);
            (t1+(v[6]+v[7])).store(out+14);
            (t3+(v[5]+v[6])).store(out+15);
        } else {
            for (unsigned k=0; k<4; ++k) out[15+k*16]=input[i/2+8*k+7];
            #pragma GCC unroll 15
            for (unsigned t = 0; t < 15; ++t) {
                v[0].store(out+t);
                for (unsigned j = 0; j < std::min(7u,14-t); ++j)
                    v[j] = v[j]+v[j+1];
            }
        }
    }
}

// SplitMix64 with independent stream labels for the experiment, never for deployment.
struct Fixture {
    u64 x;
    u64 next() {
        u64 z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    F symbol(bool nonzero) {
        F a;
        do {
            const u64 lo = next();
            a = lo | (F(next()) << 64);
        } while (a >= P || (nonzero && a == 0));
        return a;
    }
    u32 below(u32 bound) {
        const u64 cutoff = (u64(0)-bound) % bound;
        u64 a;
        do { a = next(); } while (a < cutoff);
        return a % bound;
    }
};

enum Mode { plain, full, small, doubling };
template<unsigned W> struct Entry {
    u32 index;
    std::uint16_t encoded[W];
    u32 position() const { return index; }
    u32 coefficient(unsigned j) const { return 1u + encoded[j]; }
};
template<> struct Entry<1> {
    u32 word;
    u32 position() const { return word & (N-1); }
    u32 coefficient(unsigned) const { return 1u + (word >> 21); }
};
static_assert(sizeof(Entry<1>)==4 && sizeof(Entry<2>)==8 && sizeof(Entry<4>)==12);

template<unsigned W> struct Round {
    std::vector<Entry<W>> perm;
    std::vector<F> scale;
};
template<unsigned W> struct Data {
    u32 n;
    std::vector<F> input;
    Round<W> round[2];
    Data(u32 size, u64 seed, Mode mode, u32 q, bool edge) : n(size), input(n/2) {
        if (!n || n > N || n%64) throw std::runtime_error("invalid length");
        Fixture x{seed << 16};
        for (F& a : input) a = edge ? P-1 : x.symbol(false);
        for (unsigned t = 0; t < 2; ++t) {
            Fixture order{(seed<<16)+1+t}, coeff{(seed<<16)+3+t};
            std::vector<u32> idx(n);
            std::iota(idx.begin(),idx.end(),0);
            for (u32 i=n; i>1; --i) std::swap(idx[i-1],idx[order.below(i)]);
            auto& r=round[t];
            r.perm.resize(n);
            if (mode==full) r.scale.resize(n);
            for (u32 i=0; i<n; ++i) {
                if (mode==full) r.scale[i] = edge ? P-1 : coeff.symbol(true);
                auto encoded = [&]() { return edge ? q-1 : coeff.below(q); };
                if constexpr (W==1) r.perm[i].word = idx[i] | (encoded()<<21);
                else {
                    r.perm[i].index = idx[i];
                    for (auto& a : r.perm[i].encoded) a = encoded();
                }
            }
        }
    }
};

template<Mode M, unsigned W>
void scan(const Round<W>& r, const F* in, F* out, u32 n) {
    Wide total{};
    F state[W]{};
    for (u32 i=0; i<n; i+=batch) {
        if (i+lead<n)
            for (unsigned b=0; b<batch; ++b)
                __builtin_prefetch(in+r.perm[i+lead+b].position(), 0, 1);
        F gathered[batch];
        for (unsigned b=0; b<batch; ++b) gathered[b] = in[r.perm[i+b].position()];
        for (unsigned b=0; b<batch; ++b) {
            const F x = gathered[b];
            if constexpr (M==plain || M==full) {
                if constexpr (M==plain) total = total + Wide{x,0};
                else total = total + scaled(x,r.scale[i+b]);
                out[i+b] = total.reduced();
            } else {
                const auto& e = r.perm[i+b];
                Wide value;
                if constexpr (M==doubling) {
                    const Wide y{state[0],0};
                    const F mask=F(0)-F(e.coefficient(0)-1);
                    value = Wide{x,0} + y + Wide{state[0]&mask,0};
                } else {
                    F lo=u64(x), hi=x>>64;
                    for (unsigned j=0; j<W; ++j) {
                        const auto a=e.coefficient(j);
                        lo += F(a)*u64(state[j]);
                        hi += F(a)*u64(state[j]>>64);
                    }
                    value = limbs(lo,hi);
                }
                for (unsigned j=W-1; j>0; --j) state[j]=state[j-1];
                out[i+b] = state[0] = value.reduced();
            }
        }
    }
}

template<Mode M, bool Subset, unsigned W>
[[gnu::noinline]] void encode(const Data<W>& d, F* work, F* out) {
    local<Subset>(d.input.data(),out,d.n);
    scan<M>(d.round[0],out,work,d.n);
    scan<M>(d.round[1],work,out,d.n);
}

// Independent arithmetic, dense local matrices, direct recurrences. Every
// operand is canonical so a full product plus one field element fits 256 bits.
template<unsigned W>
std::vector<F> reference(const Data<W>& d, bool subset, Mode mode) {
    const Big p=(Big(1)<<128)-159;
    u32 matrix[16][8]{};
    for (int i=0; i<16; ++i)
        for (int j=0; j<8; ++j) {
            if (subset) matrix[i][j] = i<8 ? (i==j) : (std::popcount(unsigned(i-8)&j)%2==0);
            else if (i==15) matrix[i][j]=(j==7);
            else matrix[i][j]=j==0 ? 1 : (i ? matrix[i-1][j]+matrix[i-1][j-1] : 0);
        }
    std::vector<F> a(d.n), b(d.n);
    for (u32 i=0; i<d.n; ++i) {
        Big v=0;
        for (u32 j=0; j<8; ++j) v += Big(d.input[(i/16)*8+j])*matrix[i%16][j];
        a[i]=F(v%p);
    }
    for (const auto& r : d.round) {
        for (u32 i=0; i<d.n; ++i) {
            const auto& e=r.perm[i];
            Big v=a[e.position()];
            if (mode==full) v *= r.scale[i];
            for (u32 j=0; j<std::min(W,i); ++j) v += Big(b[i-1-j])*e.coefficient(j);
            b[i]=F(v%p);
        }
        a.swap(b);
    }
    return a;
}

u64 digest(const std::vector<F>& v) {
    u64 s=0;
    for (F x : v) s=((s ^ u64(x))*0x100000001b3ULL ^ u64(x>>64))*0x100000001b3ULL;
    return s;
}

template<Mode M, unsigned W=1, bool Subset=false>
void run(std::string name, u32 n, u64 seed, u32 q, bool timing, bool edge) {
    Data<W> d(n,seed,M,q,edge);
    const auto expected=reference(d,Subset,M);
    std::vector<F> work(n), out(n);
    auto check=[&] {
        if (expected!=out) throw std::runtime_error(name+": incorrect output");
    };
    encode<M,Subset>(d,work.data(),out.data());
    check();
    if (!timing) return;
    using Clock=std::chrono::steady_clock;
    std::array<long long,samples> ns;
    for (int i=-2; i<int(samples); ++i) {
        auto start=Clock::now();
        encode<M,Subset>(d,work.data(),out.data());
        asm volatile("" : : "r"(out.data()) : "memory");
        auto end=Clock::now();
        if (i>=0) ns[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    }
    check();
    std::cout << seed << ',' << name << ',' << digest(d.input) << ',' << digest(out);
    for (auto t : ns) std::cout << ',' << t;
    std::cout << '\n';
}

void dispatch(std::string name, u32 n, u64 seed, bool timing, bool edge) {
    if (name=="subset") run<plain,1,true>(name,n,seed,1,timing,edge);
    else if (name=="newton") run<plain>(name,n,seed,1,timing,edge);
    else if (name=="scaled") run<full>(name,n,seed,1,timing,edge);
    else if (name=="double") run<doubling>(name,n,seed,2,timing,edge);
    else if (name=="w2") run<small,2>(name,n,seed,2048,timing,edge);
    else if (name=="w4") run<small,4>(name,n,seed,65536,timing,edge);
    else if (name.starts_with("q")) {
        auto q=std::stoul(name.substr(1));
        if (q<2 || q>256 || !std::has_single_bit(q)) throw std::runtime_error("invalid q");
        run<small>(name,n,seed,q,timing,edge);
    } else throw std::runtime_error("unknown case");
}

int main(int argc, char** argv) {
    if (argc==2 && std::string(argv[1])=="check") {
        const std::array<F,9> edge{0,1,158,159,F(1)<<64,(F(1)<<64)-1,P/2,P-2,P-1};
        for (F a : edge) for (F b : edge)
            if (scaled(a,b).reduced()!=F((Big(a)*b)%Big(P)))
                throw std::runtime_error("edge product");
        for (const auto& name : {"subset","newton","scaled","double","q2","q4","q8",
                                 "q16","q32","q64","q128","q256","w2","w4"})
            for (u32 n : {64u,256u,320u,4096u})
                for (bool extreme : {false,true}) dispatch(name,n,n,false,extreme);
        std::cout << "All 81 boundary products and 112 complete encodings passed.\n";
    } else if (argc==3) {
        dispatch(argv[1],N,std::stoull(argv[2]),true,false);
    } else {
        std::cerr << "usage: encode check | encode CASE SEED\n";
        return 1;
    }
}
