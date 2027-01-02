#pragma once
#include "sequential/ordered_solve.h"
#include "core/reduction.h"

namespace om::ordered {
using Column = std::vector<double>;

struct NativeAlgebra {
    template<class F> auto compute(F f) const {return f();}
    double norm(const double* a,std::size_t n) const {return optomech::reduction::dot(a,a,n);}
    Column gradient(const double* r,const double* j,std::size_t rows,std::size_t n) const {
        Column g(n);
        for (std::size_t k=0;k<n;++k) g[k]=optomech::reduction::dot(j+rows*k,r,rows);
        return g;
    }
    auto factor(const double* j,std::size_t rows,std::size_t,
                const std::vector<std::size_t>& active,const Column& gradient) const {
        const auto n=active.size();
        if (n>4096) throw std::invalid_argument("Too many free variables for the native solver");
        Column h(n*n),g(n);
        for (std::size_t i=0;i<n;++i) {
            g[i]=gradient[active[i]];
            for (std::size_t k=0;k<=i;++k)
                h[k*n+i]=h[i*n+k]=optomech::reduction::dot(j+rows*active[i],j+rows*active[k],rows);
        }
        return [h=std::move(h),g=std::move(g)](double d) {
            return optomech::optimization::damped_step(h,g,d);
        };
    }
};
}
