// Exercise internal solver decisions without timing thresholds or Python bindings.
#include "ordered_box.h"
#include <stdexcept>

using namespace om::ordered;

static void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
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
