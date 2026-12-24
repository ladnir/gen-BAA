// The build extracts the shared code, without main(), from ../encode.cpp.
#include "forward.hpp"

// E = A2 P2 A1 P1 B.  Apply A2^T, then A1^T P2^T, then B^T P1^T.
// Invert the permutations and shift the tap arrays at setup. For reverse
// step i, tap j multiplies state i+j and takes its coefficient from row i+j.
template<Mode M, unsigned W> struct Plan {
    u32 n;
    std::vector<u32> local_index;
    std::vector<std::array<std::uint16_t,W>> first;
    std::vector<Entry<W>> second;
    std::vector<F> scales[2];

    explicit Plan(const Data<W>& d) : n(d.n), local_index(n), second(n) {
        for (u32 i=0; i<n; ++i) {
            local_index[d.round[0].perm[i].position()] = i;
            auto& e = second[d.round[1].perm[i].position()];
            if constexpr (W==1) e.word=i;
            else e.index=i;
        }
        if constexpr (M==full) {
            for (unsigned t=0; t<2; ++t) scales[t]=d.round[t].scale;
        }
        if constexpr (M==small) {
            first.resize(n);
            for (u32 i=0; i<n; ++i) for (unsigned j=0; j<W; ++j) {
                u32 row=i+1+j;
                if (row>=n) continue;
                first[i][j] = d.round[1].perm[row].coefficient(j)-1;
                const u32 a = d.round[0].perm[row].coefficient(j)-1;
                if constexpr (W==1) second[i].word |= a<<21;
                else second[i].encoded[j]=a;
            }
        }
    }
};

template<bool First, Mode M, unsigned W>
void reverse_scan(const Plan<M,W>& p, const F* input, F* out) {
    F state[W]{};
    Wide sum{};
    for (u32 end=p.n; end>0; end-=batch) {
        if constexpr (!First) {
            if (end>lead)
                for (unsigned b=0; b<batch; ++b)
                    __builtin_prefetch(input+p.second[end-1-lead-b].position(),0,1);
        }
        F gathered[batch];
        for (unsigned b=0; b<batch; ++b) {
            const u32 i=end-1-b;
            if constexpr (First) gathered[b]=input[i];
            else gathered[b]=input[p.second[i].position()];
        }
        for (unsigned b=0; b<batch; ++b) {
            const u32 i=end-1-b;
            const F x=gathered[b];
            if constexpr (M==small) {
                F lo=u64(x), hi=x>>64;
                for (unsigned j=0; j<W; ++j) {
                    u32 a;
                    if constexpr (First) a=1u+p.first[i][j];
                    else a=p.second[i].coefficient(j);
                    lo += F(a)*u64(state[j]);
                    hi += F(a)*u64(state[j]>>64);
                }
                for (unsigned j=W-1; j>0; --j) state[j]=state[j-1];
                out[i]=state[0]=limbs(lo,hi).reduced();
            } else {
                sum=sum+Wide{x,0};
                if constexpr (M==full)
                    out[i]=scaled(sum.reduced(),p.scales[First ? 1 : 0][i]).reduced();
                else out[i]=sum.reduced();
            }
        }
    }
}

template<bool Subset>
void reverse_local(const F* input, const u32* idx, F* out, u32 n) {
    for (u32 i=0; i<n; i+=64) {
        if (i+lead<n)
            for (unsigned j=0; j<64; ++j) __builtin_prefetch(input+idx[i+lead+j],0,1);
        // Four blocks of sixteen symbols, grouped by the two eight-symbol halves.
        F g[64];
        for (unsigned k=0; k<4; ++k) for (unsigned j=0; j<8; ++j) {
            g[8*k+j]=input[idx[i+16*k+j]];
            g[32+8*k+j]=input[idx[i+16*k+8+j]];
        }
        Local v[8]{};
        if constexpr (Subset) {
            // B_sub^T(u,v) = u + H v. The binary incidence matrix H is symmetric.
            Local b[8];
            for (unsigned j=0; j<8; ++j) b[j]=Local::load(g+32+j);
            const Local t1=b[0]+b[1], t2=b[0]+b[2], t3=b[0]+b[3];
            const Local r=b[1]+b[3], s=b[5]+b[7];
            v[1]=t2+(b[4]+b[6]);
            v[0]=v[1]+(r+s);
            v[2]=t1+(b[4]+b[5]);
            v[3]=t3+(b[4]+b[7]);
            v[4]=t2+r;
            v[5]=t2+s;
            v[6]=t1+(b[6]+b[7]);
            v[7]=t3+(b[5]+b[6]);
            for (unsigned j=0; j<8; ++j) v[j]=v[j]+Local::load(g+j);
        } else {
            // Transpose the finite-difference updates in reverse order.
            // Output j sums at most C(15,j+1)+1 < 2^14 terms with multiplicity.
            v[7]=Local::load(g+39);
            #pragma GCC unroll 15
            for (int t=14; t>=0; --t) {
                v[0]=v[0]+Local::load(g+(t<8 ? t : t+24));
                if (t>0) for (int j=std::min(7,15-t); j>0; --j)
                    v[j]=v[j]+v[j-1];
            }
        }
        F packed[64];
        for (unsigned j=0; j<8; ++j) v[j].store(packed+j);
        for (unsigned k=0; k<4; ++k) std::copy_n(packed+16*k,8,out+i/2+8*k);
    }
}

template<bool Subset, Mode M, unsigned W>
[[gnu::noinline]] void transpose(const Plan<M,W>& p, const F* in, F* a, F* b, F* out) {
    reverse_scan<true>(p,in,a);
    reverse_scan<false>(p,a,b);
    reverse_local<Subset>(b,p.local_index.data(),out,p.n);
}

// Independent exact reference. Propagate each adjoint to earlier coordinates
// using the original forward taps, then scatter with the forward permutation.
// For small coefficients the intermediate sums are below 2^147. Full-field
// input scaling occurs after reduction and its product fits in 256 bits.
template<unsigned W>
std::vector<F> exact_transpose(const Data<W>& d, const std::vector<F>& z,
                               Mode mode, bool subset) {
    const Big p=(Big(1)<<128)-159;
    std::vector<F> a=z, out(d.n/2);
    for (int t=1; t>=0; --t) {
        std::vector<Big> adj(a.begin(),a.end());
        const auto& r=d.round[t];
        for (u32 i=d.n; i-->0;) {
            const Big v=adj[i]%p;
            for (unsigned j=0; j<std::min(i,W); ++j)
                adj[i-1-j] += v*r.perm[i].coefficient(j);
            a[r.perm[i].position()]=F(mode==full ? (v*r.scale[i])%p : v);
        }
    }
    for (u32 i=0; i<d.n; i+=16) for (unsigned j=0; j<8; ++j) {
        Big x=0;
        if (subset) {
            x=a[i+j];
            for (unsigned l=0; l<8; ++l)
                if (std::popcount(j&l)%2==0) x += a[i+8+l];
        } else {
            if (j==7) x=a[i+15];
            unsigned choose=1;
            for (unsigned t=j; t<15; ++t) {
                x += Big(a[i+t])*choose;
                choose = choose*(t+1)/(t+1-j);
            }
        }
        out[i/2+j]=F(x%p);
    }
    return out;
}

F dot(const std::vector<F>& a, const std::vector<F>& b) {
    if (a.size()!=b.size()) throw std::runtime_error("dot length");
    const Big p=(Big(1)<<128)-159;
    Big sum=0;
    for (std::size_t i=0; i<a.size(); ++i) sum=(sum+Big(a[i])*b[i])%p;
    return F(sum);
}

template<Mode M, unsigned W=1, bool Subset=false>
void measure(std::string name, u32 n, u64 seed, u32 q, bool timing, bool edge) {
    Data<W> d(n,seed,M,q,edge);
    Plan<M,W> plan(d);
    Fixture f{(seed<<16)+5};
    std::vector<F> z(n), a(n), b(n), out(n/2);
    for (F& s : z) s=edge ? P-1 : f.symbol(false);
    const auto expected=exact_transpose(d,z,M,Subset);
    auto check=[&] {
        if (out!=expected) throw std::runtime_error(name+": incorrect transpose");
    };
    encode<M,Subset>(d,a.data(),b.data());
    const auto lhs=dot(z,b);
    transpose<Subset>(plan,z.data(),a.data(),b.data(),out.data());
    check();
    if (lhs!=dot(d.input,out)) throw std::runtime_error(name+": adjoint identity");
    if (!timing) return;
    using Clock=std::chrono::steady_clock;
    std::array<long long,samples> ns;
    for (int i=-2; i<int(samples); ++i) {
        auto start=Clock::now();
        transpose<Subset>(plan,z.data(),a.data(),b.data(),out.data());
        asm volatile("" : : "r"(out.data()) : "memory");
        auto end=Clock::now();
        if (i>=0) ns[i]=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    }
    check();
    std::cout << seed << ',' << name << ',' << digest(z) << ',' << digest(out);
    for (auto t : ns) std::cout << ',' << t;
    std::cout << '\n';
}

void execute(std::string name, u32 n, u64 seed, bool timing, bool edge) {
    if (name=="scaled") measure<full>(name,n,seed,1,timing,edge);
    else if (name=="newton") measure<plain>(name,n,seed,1,timing,edge);
    else if (name=="subset") measure<plain,1,true>(name,n,seed,1,timing,edge);
    else if (name=="q64") measure<small>(name,n,seed,64,timing,edge);
    else if (name=="w2") measure<small,2>(name,n,seed,2048,timing,edge);
    else if (name=="w4") measure<small,4>(name,n,seed,65536,timing,edge);
    else throw std::runtime_error("unknown case");
}

int main(int argc, char** argv) {
    if (argc==2 && std::string(argv[1])=="check") {
        for (const auto& name : {"scaled","newton","subset","q64","w2","w4"})
            for (u32 n : {64u,256u,320u,4096u})
                for (bool edge : {false,true}) execute(name,n,n,false,edge);
        std::cout << "All 48 transpose and inner product checks passed.\n";
    } else if (argc==3) {
        execute(argv[1],N,std::stoull(argv[2]),true,false);
    } else {
        std::cerr << "usage: transpose check | transpose CASE SEED\n";
        return 1;
    }
}
