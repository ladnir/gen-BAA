// Same field, fixtures, SIMD layout and scans as the two main experiments.
// run.py extracts the existing implementations without their main functions.
#include "reverse.hpp"

// Systematic RS on 1,...,16. The eight inputs are f(1),...,f(8).
// After changing the signs of the even-indexed inputs (zero-based), a
// triangle of sums gives the backward differences of orders 7,...,0 at 8.
// All Lagrange parity coefficients in column j have sign (-1)^(7-j).
// Negate modulo p by subtracting each limb from the same multiple of p.
// Forward we need only 2p. In reverse a column sums at most 314523 terms.
// Even with the biases, every limb stays below 2^64 (checked below).
template<u64 K>
inline Local negative(Local x) {
    return {K*(Local::mask-158)-x.lo, K*Local::mask-x.mid,
            K*(Local::mask>>1)-x.hi};
}

void rs_local(const F* in, F* out, u32 n) {
    for (u32 i=0; i<n; i+=64) {
        for (unsigned k=0; k<4; ++k) std::copy_n(in+i/2+8*k,8,out+i+16*k);
        Local v[8];
        for (unsigned j=0; j<8; ++j) {
            v[j]=Local::load(in+i/2+j);
            if (j%2==0) v[j]=negative<2>(v[j]);
        }
        #pragma GCC unroll 7
        for (int h=7; h>0; --h)
            for (int j=0; j<h; ++j) v[j]=v[j]+v[j+1];
        #pragma GCC unroll 8
        for (unsigned t=0; t<8; ++t) {
            for (int j=1; j<8; ++j) v[j]=v[j]+v[j-1];
            v[7].store(out+i+8+t);
        }
    }
}

void rs_reverse_local(const F* in, const u32* idx, F* out, u32 n) {
    for (u32 i=0; i<n; i+=64) {
        if (i+lead<n)
            for (unsigned j=0; j<64; ++j) __builtin_prefetch(in+idx[i+lead+j],0,1);
        F g[64];
        for (unsigned k=0; k<4; ++k) for (unsigned j=0; j<8; ++j) {
            g[8*k+j]=in[idx[i+16*k+j]];
            g[32+8*k+j]=in[idx[i+16*k+8+j]];
        }
        Local v[8]{};
        #pragma GCC unroll 8
        for (int t=7; t>=0; --t) {
            v[7]=v[7]+Local::load(g+32+t);
            for (int j=7; j>0; --j) v[j-1]=v[j-1]+v[j];
        }
        #pragma GCC unroll 7
        for (int h=1; h<=7; ++h)
            for (int j=h-1; j>=0; --j) v[j+1]=v[j+1]+v[j];
        F packed[64];
        for (unsigned j=0; j<8; ++j) {
            if (j%2==0) v[j]=negative<1<<20>(v[j]);
            (v[j]+Local::load(g+j)).store(packed+j);
        }
        for (unsigned k=0; k<4; ++k) std::copy_n(packed+16*k,8,out+i/2+8*k);
    }
}

[[gnu::noinline]] void rs_forward(const Data<1>& d, F* work, F* out) {
    rs_local(d.input.data(),out,d.n);
    scan<full>(d.round[0],out,work,d.n);
    scan<full>(d.round[1],work,out,d.n);
}

[[gnu::noinline]] void rs_reverse(const Plan<full,1>& p, const F* z, F* a, F* b, F* out) {
    reverse_scan<true>(p,z,a);
    reverse_scan<false>(p,a,b);
    rs_reverse_local(b,p.local_index.data(),out,p.n);
}

// Independent dense interpolation on points 1,...,16, using integer ratios.
constexpr int lagrange(int i, int j) {
    int num=1, den=1;
    for (int h=1; h<=8; ++h) if (h!=j) {
        num*=i-h;
        den*=j-h;
    }
    if (num%den) throw "nonintegral coefficient";
    return num/den;
}

static_assert([] {
    int col[8]{};
    for (int i=9; i<=16; ++i) {
        int row=0;
        for (int j=0; j<8; ++j) {
            const int a=lagrange(i,j+1)*(j%2 ? 1 : -1);
            if (a<=0) return false;
            row+=a*(j%2 ? 1 : 2);
            col[j]+=a;
        }
        if (row>=(1<<20)) return false;
    }
    return *std::max_element(col,col+8)<=314523;
}());

std::vector<F> dense_rs(const std::vector<F>& input, bool reverse) {
    const unsigned rows=reverse ? 8 : 16, cols=reverse ? 16 : 8;
    std::vector<F> out(input.size()/cols*rows);
    int m[16][16]{};
    for (unsigned i=0; i<rows; ++i) for (unsigned j=0; j<cols; ++j)
        m[i][j]=reverse ? lagrange(j+1,i+1) : lagrange(i+1,j+1);
    for (u32 b=0; b<input.size()/cols; ++b) for (unsigned i=0; i<rows; ++i) {
        Big sum=0;
        for (unsigned j=0; j<cols; ++j) {
            const F x=input[b*cols+j];
            const int a=m[i][j];
            sum+=Big(a<0 ? P-x : x)*std::abs(a);
        }
        out[b*rows+i]=F(sum%Big(P));
    }
    return out;
}

// Direct modular prefix or suffix sums with the original forward indices.
std::vector<F> exact_scans(const Data<1>& d, std::vector<F> in, bool reverse) {
    std::vector<F> out(d.n);
    for (int t=0; t<2; ++t) {
        const auto& r=d.round[reverse ? 1-t : t];
        Big sum=0;
        for (u32 k=0; k<d.n; ++k) {
            const u32 i=reverse ? d.n-1-k : k, j=r.perm[i].position();
            if (reverse) {
                sum=(sum+in[i])%Big(P);
                out[j]=F((sum*r.scale[i])%Big(P));
            } else {
                sum=(sum+Big(in[j])*r.scale[i])%Big(P);
                out[i]=F(sum);
            }
        }
        in.swap(out);
    }
    return in;
}

template<class Call>
void record(const std::string& name, u64 seed, const std::vector<F>& input,
            std::vector<F>& out, const std::vector<F>& expected, Call call, bool timing) {
    auto check=[&] {
        if (out!=expected) throw std::runtime_error(name+": incorrect output");
    };
    call();
    check();
    if (!timing) return;
    using Clock=std::chrono::steady_clock;
    std::array<long long,samples> ns;
    for (int i=-2; i<int(samples); ++i) {
        auto start=Clock::now();
        call();
        asm volatile("" : : "r"(out.data()) : "memory");
        auto end=Clock::now();
        if (i>=0) ns[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    }
    check();
    std::cout << seed << ',' << name << ',' << digest(input) << ',' << digest(out);
    for (auto t : ns) std::cout << ',' << t;
    std::cout << '\n';
}

void trial(std::string name, u32 n, u64 seed, bool timing, bool edge) {
    const auto kind=name.substr(2);
    if (name[0]=='f' && kind!="rs") return dispatch(kind,n,seed,timing,edge);
    if (name[0]=='t' && kind!="rs") return execute(kind,n,seed,timing,edge);
    Data<1> d(n,seed,full,1,edge);
    std::vector<F> a(n), b(n);
    if (name=="f-rs") {
        auto expected=exact_scans(d,dense_rs(d.input,false),false);
        record(kind,seed,d.input,b,expected,[&]{ rs_forward(d,a.data(),b.data()); },timing);
    } else if (name=="t-rs") {
        Plan<full,1> plan(d);
        Fixture f{(seed<<16)+5};
        std::vector<F> z(n), out(n/2);
        for (F& s : z) s=edge ? P-1 : f.symbol(false);
        auto expected=dense_rs(exact_scans(d,z,true),true);
        rs_forward(d,a.data(),b.data());
        const auto lhs=dot(z,b);
        auto call=[&]{ rs_reverse(plan,z.data(),a.data(),b.data(),out.data()); };
        call();
        if (lhs!=dot(d.input,out)) throw std::runtime_error("RS adjoint identity");
        record(kind,seed,z,out,expected,call,timing);
    } else if (name=="b-rs") {
        record(kind,seed,d.input,b,dense_rs(d.input,false),
               [&]{ rs_local(d.input.data(),b.data(),n); },timing);
    } else if (name=="b-newton") {
        // Identity permutations and unit feedback would still sum the inputs.
        // Check the local map directly via its binomial matrix instead.
        std::vector<F> expected(n);
        for (u32 i=0; i<n; i+=16) {
            for (unsigned t=0; t<15; ++t) {
                Big sum=0;
                unsigned c=1;
                for (unsigned j=0; j<=std::min(t,7u); ++j) {
                    sum+=Big(d.input[i/2+j])*c;
                    c=c*(t-j)/(j+1);
                }
                expected[i+t]=F(sum%Big(P));
            }
            expected[i+15]=d.input[i/2+7];
        }
        record(kind,seed,d.input,b,expected,
               [&]{ local<false>(d.input.data(),b.data(),n); },timing);
    } else throw std::runtime_error("unknown case");
}

int main(int argc, char** argv) {
    if (argc==2 && std::string(argv[1])=="check") {
        for (const auto& name : {"f-rs","t-rs","b-rs","b-newton","f-scaled","t-scaled","f-q64","t-q64"})
            for (u32 n : {64u,256u,320u,4096u})
                for (bool edge : {false,true}) trial(name,n,n,false,edge);
        std::cout << "All 64 systematic comparison checks passed.\n";
    } else if (argc==3) {
        trial(argv[1],N,std::stoull(argv[2]),true,false);
    } else return 1;
}
