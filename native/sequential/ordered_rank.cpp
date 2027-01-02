#include "sequential/ordered_box.h"

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
extern "C" void dsyevd_(char*,char*,int*,double*,int*,double*,double*,int*,int*,int*,int*);
#endif

namespace om::ordered {
// Row-major upper storage is column-major lower. DSYEVD returns eigenvectors
// as columns, which symmetric_step reads as rows. Preserve a for retries.
Column lapack_axes(Column& a,std::size_t n) {
    if (n<32 || n>16384) return {};
    int dim=static_cast<int>(n), info=0;
    int lwork=1+6*dim+2*dim*dim, liwork=3+5*dim;
    Column v=a, values(n), work(lwork);
    std::vector<int> iwork(liwork);
    char vectors='V',lower='L';
    dsyevd_(&vectors,&lower,&dim,v.data(),&dim,values.data(),
            work.data(),&lwork,iwork.data(),&liwork,&info);
    if (info || !std::all_of(v.begin(),v.end(),[](double x){ return std::isfinite(x); })) return {};
    // Retain the portable rank decision for modes close to the cutoff.
    const double cutoff=n*std::numeric_limits<double>::epsilon()*
        std::max(std::abs(values.front()),std::abs(values.back()));
    for (double x:values)
        if (!std::isfinite(x) || (std::abs(x)>=cutoff*.5 && std::abs(x)<=cutoff*2)) return {};
    for (std::size_t i=0;i<n;++i) a[i*n+i]=values[i];
    return v;
}
} // namespace om::ordered
