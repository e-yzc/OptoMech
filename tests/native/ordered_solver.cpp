// Exercise internal solver decisions without timing thresholds or Python bindings.
#include "sequential/ordered_box.h"
#include "sequential/ordered_normal.h"
#include "sequential/ordered_derivatives.h"
#include <stdexcept>

using namespace om::ordered;

static void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    // A larger team must not turn an analytical model into differences.
    constexpr std::size_t mib=1024*1024;
    const auto tight=spot_work(16*mib,17000,100,10,9);
    check(tight.spectra==1 && tight.strips==8 && tight.columns==100,"scratch team limit");
    const auto tiled=spot_work(8*mib,32768,100,10,9);
    check(tiled.spectra==1 && tiled.strips==10 && tiled.columns>0 && tiled.columns<100,
          "expected analytical column tiles");
    const auto desktop=spot_work(512*mib,32768,100,10,9);
    check(desktop.spectra==9 && desktop.strips==10 && desktop.columns==100,"desktop budget");
    const auto limited=spot_work(16*mib,8192,100,10,9);
    check(limited.spectra==1 && limited.strips==10,"memory starved strip pool");

    // Deliberately split the pairwise reduction tree inside leaves.
    constexpr std::size_t rows=16403;
    Column data(4*rows);
    for (std::size_t i=0;i<data.size();++i) data[i]=std::sin(i*.01);
    NormalTree model(rows,3,4,true),transpose(rows,3,4,false);
    for (std::size_t i=0;i<rows;) {
        auto count=std::min<std::size_t>(3333,rows-i);
        Column panel(4*count);
        for (std::size_t j=0;j<4;++j)
            std::copy_n(data.data()+j*rows+i,count,panel.data()+j*count);
        model.add(panel.data(),count);
        transpose.add(panel.data(),count,data.data()+rows+i);
        i+=count;
    }
    auto normal=model.finish(),product=transpose.finish();
    for (std::size_t i=0;i<3;++i) {
        for (std::size_t j=0;j<4;++j) {
            auto expected=optomech::reduction::dot(data.data()+(i+1)*rows,data.data()+j*rows,rows);
            check(normal[j ? 3+i*3+j-1 : i]==expected,"streamed Gram reduction order");
            if (j==1) check(product[i]==expected,"streamed transpose product");
        }
    }

    // Cover the scalar tail and both sides of the pairwise split.
    Column left(2051),right(2051),other(2051);
    for (std::size_t i=0;i<left.size();++i) {
        left[i]=std::sin(double(i));
        right[i]=(i%3 ? 1. : -1.)/(1+i);
        other[i]=std::cos(double(i));
    }
    for (auto count:{1,7,8,63,64,127,128,129,256,257,2051}) {
        auto pair=dot_pair(left.data(),right.data(),other.data(),count);
        check(pair.x==optomech::reduction::dot(left.data(),right.data(),count) &&
              pair.y==optomech::reduction::dot(left.data(),other.data(),count),"Gram reduction order");
    }

    // Only the upper triangle is live. Duplicate the first two directions
    // and check the minimum-norm solution as well as a negative mode.
    constexpr std::size_t n=40;
    Column matrix(n*n),rhs(n,2.);
    for (std::size_t i=0;i<n;++i) matrix[i*n+i]=1.;
    matrix[1]=1.;
    matrix.back()=-2.;
#ifdef OM_ORDERED_LAPACK
    auto copy=matrix;
    check(!lapack_axes(copy,n).empty(),"large rank backend unused");
    copy=matrix;
    copy.back()=2*n*std::numeric_limits<double>::epsilon();
    const auto original=copy;
    check(lapack_axes(copy,n).empty() && copy==original,"ambiguous rank retry");
#endif
    const auto step=symmetric_step(matrix,rhs);
    for (std::size_t i=0;i<n;++i)
        check(std::abs(step[i]-(i<2 ? -1. : i+1==n ? 1. : -2.))<1e-12,"rank-deficient step");

    // A zero first column must not hide a witness in the remaining block.
    Column h{0,0,0, 0,1,0, 0,0,1};
    check(excludes_spectral_target(h,{1e-6,1,1}),"missed independent columns");

    // Weak columns below the damping floor. In scaled coordinates the
    // eigenvalues are 1, 1e-6, 1e-18, with the residual in direction two.
    const Column d{1,1e-12,1e-12}, w{1,1e-6,1e-6};
    h={1,0,0, 0,1e-18,0, 0,0,1e-30};
    check(!excludes_spectral_target(h,w),"screened a real trigger");
    check(std::abs(spectral_target(h,d,{0,1e-9,0},1.)-4e-7)<1e-18,"lost spectral damping");
    h[4]=1.005e-17;
    check(!excludes_spectral_target(h,w),"screened inside the safety margin");
    h[4]=1.02e-17;
    check(excludes_spectral_target(h,w),"missed a separated second eigenvalue");
    check(!excludes_spectral_target(Column(9,1.),{1,1,1}),"screened a rank-one model");

    for (const bool trust:{false,true}) {
        for (const std::size_t n:{6,32,100}) {
            Column a(n*n),diag(n,1.),g(n,.25),lo(n,-1.),hi(n,1.);
            for (std::size_t i=0;i<n;++i) a[i*n+i]=1.;
            const auto regular=box_step(a,diag,g,lo,hi,1e-10,trust);
            check(box_step(a,diag,g,lo,hi,1e-10,trust,true)==regular,"lost cheap candidate");

            // An invisible variable forces the rank fallback. The optional
            // proposal may be declined, but the regular solve must still work.
            a.back()=g.back()=0.;
            diag.back()=1e-12;
            const auto low=box_step(a,diag,g,lo,hi,1e-10,trust,true);
            check(low.empty()==(n>=32),"unexpected speculative rank policy");
            const auto step=box_step(a,diag,g,lo,hi,1e-10,trust);
            check(step.size()==n && std::abs(step.front()+.25)<1e-9 && step.back()==0.,
                  "ordinary rank-aware step failed");
            if (!low.empty()) check(low==step,"small rank solve changed");
        }
    }
}
