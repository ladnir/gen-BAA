// Floating point search only.  Verification does not depend on this code.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
constexpr int cap = 33;

struct State {
    int z, i, o, c, rank;
    bool full;
    double p;
};

struct Scan {
    State row[cap]{};
    int size;

    Scan(int width, int q) {
        int id[16][5]{};
        size = 1;
        for (int m = 1; m < (1 << width); ++m)
            for (int r = 1; r <= __builtin_popcount(m); ++r)
                id[m][r] = size++;
        for (int m = 1; m < (1 << width); ++m) {
            int d = (2*m) & ((1 << width) - 1);
            int k = __builtin_popcount(d);
            for (int r = 1; r <= __builtin_popcount(m); ++r) {
                row[id[m][r]] = {
                    id[d][std::min(r, k)],
                    id[d+1][std::min(r, k+1)],
                    id[d+1][std::min(r, k)+1],
                    r >= 2 ? id[d][std::min(r-1, k)] : -1,
                    r, r == __builtin_popcount(m), std::pow(double(q), -r)
                };
            }
        }
    }

    void step(const double *v, double *u, double x, double y, double t, double (*matrix)[cap+1] = nullptr) const {
        u[0] = v[0] + x*y*v[1];
        if (matrix) {
            matrix[0][0] = 1.;
            matrix[0][1] = x*y;
        }
        for (int j = 1; j < size; ++j) {
            auto s = row[j];
            double zero = y*v[s.i] + (s.c < 0 ? 0. : t*v[s.c]);
            double dep = zero + s.p*(v[s.z] - zero);
            double ind = y*v[s.o] + t*v[s.z];
            double next = (s.full ? zero : std::max(zero, dep)) + x*std::max(ind, dep);
            u[j] = s.rank == 1 ? next : std::max(next, u[j-1]);
            if (matrix) {
                if (s.rank > 1 && u[j-1] > next) {
                    std::copy_n(matrix[j-1], size, matrix[j]);
                    continue;
                }
                double a = (!s.full && dep>zero) ? 1. : 0.;
                double b = (dep>ind) ? x : 0.;
                double c = 1.-a + (a+b)*(1.-s.p);
                matrix[j][s.i] += c*y;
                if (s.c >= 0) matrix[j][s.c] += c*t;
                matrix[j][s.z] += (a+b)*s.p + (x-b)*t;
                matrix[j][s.o] += (x-b)*y;
            }
        }
    }

    // Shifted inverse iteration for a matrix attaining the current maxima.
    bool accelerate(double *v, double x, double y, double t, double hi) const {
        double a[cap][cap+1]{}, u[cap];
        step(v,u,x,y,t,a);
        for (int j=0;j<size;++j) {
            a[j][j] -= hi*(1+2.e-14);
            a[j][size] = -v[j];
        }
        for (int i=0; i<size; ++i) {
            if (!(a[i][i]<0)) return false;
            for (int j=i+1;j<size;++j) {
                if (a[j][i]==0.) continue;
                double m = a[j][i]/a[i][i];
                for (int k=i+1;k<=size;++k) a[j][k] -= m*a[i][k];
            }
        }
        for (int i=size-1;i>=0;--i) {
            double s = a[i][size];
            for (int k=i+1;k<size;++k) s -= a[i][k]*u[k];
            u[i] = s/a[i][i];
            if (!(u[i]>0) || !std::isfinite(u[i])) return false;
        }
        for (int j=0; j<size; ++j) {
            v[j] = u[j]/u[0];
            if (row[j].rank>1) v[j]=std::max(v[j],v[j-1]);
        }
        return true;
    }

    double evaluate(double x, double y, double t, bool sparse, double* out, double* constant) const {
        double u[cap], v[cap], a[cap];
        std::fill_n(v, size, 1.);
        const int terminal = sparse ? 16 : 0;
        for (int i = 0; i < terminal; ++i) {
            step(v, u, x, y, t);
            std::copy_n(u, size, v);
        }
        std::copy_n(v, size, a);
        double scale = 1./v[0];
        for (int j=0; j<size; ++j) v[j] *= scale;
        for (int count=0; count<100; ++count) {
            step(v,u,x,y,t);
            double lo=u[0], hi=u[0];
            for (int j=1; j<size; ++j) {
                double ratio=u[j]/v[j];
                lo=std::min(lo,ratio);
                hi=std::max(hi,ratio);
            }
            if (hi-lo<1.e-13*lo || count==99) {
                double c=0;
                for (int j=0; j<size; ++j) {
                    c=std::max(c, a[j]/v[j]);
                    if(out) out[j]=v[j]/v[0];
                }
                if (constant) *constant=std::log(c)-terminal*std::log(hi);
                return std::log(hi);
            }
            if (count>8 && accelerate(v,x,y,t,hi)) continue;
            double inv=1./u[0];
            for(int j=0; j<size; ++j) v[j]=u[j]*inv;
        }
        return 0;
    }
};
}

extern "C" double scan(int w, double x, double y, double t, int sparse, double* out, double* c) {
    static const Scan w2(2,2048),w4(4,65536);
    return (w==2?w2:w4).evaluate(std::exp(x),std::exp(y),std::exp(-t),sparse,out,c);
}
