#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace om::ordered::surface {

// All wavelengths contributing to the same spot share a single centroid
// and power sum. First accumulate the centroid and log-power derivatives.
inline void moments(const double* rays,const double* slopes,std::size_t n,std::size_t m,
                    double cx,double cy,double* out) {
    for (std::size_t j=0;j<m;++j) {
        double x=0,y=0,p=0;
        for (std::size_t i=0;i<n;++i) {
            const auto* r=rays+9*i;
            const auto* d=slopes+3*(j*n+i);
            x+=r[5]*(d[0]+d[2]*(r[0]-cx));
            y+=r[5]*(d[1]+d[2]*(r[1]-cy));
            p+=r[5]*d[2];
        }
        out[3*j]=x; out[3*j+1]=y; out[3*j+2]=p;
    }
}

// Keep one strip of signed residual derivatives. The final column of the
// Gram matrix contains J^T r. Scalar RMS targets only need this column.
inline void normal(const double* rays,const double* slopes,std::size_t n,std::size_t m,
                   double cx,double cy,double power,const double* mean,bool gram,double* out) {
    constexpr std::size_t block=128;
    const auto stride=gram ? m+1 : 1;
    std::fill_n(out,m*stride,0.);
    std::vector<double> rows((m+1)*block*2);
    for (std::size_t start=0;start<n;start+=block) {
        const auto size=std::min(n-start,block);
        double weight[block];
        auto* residual=rows.data()+m*block*2;
        for (std::size_t i=0;i<size;++i) {
            const auto* r=rays+9*(i+start);
            weight[i]=std::sqrt(r[5]/power);
            residual[2*i]=weight[i]*(r[0]-cx);
            residual[2*i+1]=weight[i]*(r[1]-cy);
        }
        for (std::size_t j=0;j<m;++j) {
            auto* row=rows.data()+j*block*2;
            const auto* center=mean+3*j;
            for (std::size_t i=0;i<size;++i) {
                const auto* d=slopes+3*(j*n+start+i);
                const double dp=.5*(d[2]-center[2]);
                row[2*i]=weight[i]*(d[0]-center[0])+dp*residual[2*i];
                row[2*i+1]=weight[i]*(d[1]-center[1])+dp*residual[2*i+1];
            }
        }
        for (std::size_t j=0;j<m;++j) {
            const auto* row=rows.data()+j*block*2;
            for (std::size_t k=gram ? j : m;k<=m;++k) {
                const auto* other=rows.data()+k*block*2;
                double a=0,b=0,c=0,d=0;
                std::size_t i=0;
                for (;i+4<=2*size;i+=4) {
                    a+=row[i]*other[i]; b+=row[i+1]*other[i+1];
                    c+=row[i+2]*other[i+2]; d+=row[i+3]*other[i+3];
                }
                if (i<2*size) {a+=row[i]*other[i]; b+=row[i+1]*other[i+1];}
                out[j*stride+(gram ? k : 0)]+=(a+b)+(c+d);
            }
        }
    }
    if (gram) for (std::size_t j=0;j<m;++j)
        for (std::size_t k=0;k<j;++k) out[j*stride+k]=out[k*stride+j];
}
} // namespace om::ordered::surface
