#pragma once
#include "sequential/ordered_tangent.h"

namespace om::ordered {
// Transpose the local forward recurrence for three output seeds: detector
// X, detector Y and log transmitted power. Each face contributes just two
// local derivatives regardless of the number of parameters in the train.
struct FaceGradient {
    double length[3][strip], curvature[3][strip];
};

inline bool reverse_spot(const std::vector<Face>& faces,const std::vector<Variation>& vars,
                         const Columns* path,FaceGradient* local,std::size_t first,
                         std::size_t n,std::size_t rays,std::size_t base,std::size_t stride,
                         double* columns,double* logs) {
    const auto last=faces.size()-1;
    const auto& exit=path[last];
    struct Adjoint { double x[strip],y[strip],dx[strip],dy[strip],dz[strip]; };
    Adjoint bar[3]{};
    for (std::size_t i=0;i<n;++i) {
        const double t=(faces.back().vertex-exit.z[i])/exit.dz[i];
        const double sx=exit.dx[i]/exit.dz[i],sy=exit.dy[i]/exit.dz[i];
        bar[0].x[i]=bar[1].y[i]=1.;
        bar[0].dx[i]=bar[1].dy[i]=t;
        bar[0].dz[i]=-t*sx;
        bar[1].dz[i]=-t*sy;
        local[last].length[0][i]=sx;
        local[last].length[1][i]=sy;
        local[last].length[2][i]=0.;
    }
    for (std::size_t k=last;k-->first;) {
        const auto& a=path[k];
        const auto& b=path[k+1];
        const auto& face=faces[k];
        const double c=face.curvature,mu=face.ratio;
        FaceFactors<128> factors;
        if (!factors.compute(face,n,a,b)) return false;
        for (int seed=0;seed<3;++seed) {
            auto& q=bar[seed];
            for (std::size_t i=0;i<n;++i) {
                const double x=b.x[i],y=b.y[i],h=b.z[i]-face.vertex;
                const double mx=c*x,my=c*y,mz=c*h-1.;
                const double sx=factors.sx[i],sy=factors.sy[i];
                // Refraction and Fresnel power share the incident cosine.
                const double u=factors.dg[i]*(q.dx[i]*mx+q.dy[i]*my+q.dz[i]*mz)
                               +(seed==2 ? factors.dlog[i] : 0.);
                const double nx=factors.g[i]*q.dx[i]-u*a.dx[i];
                const double ny=factors.g[i]*q.dy[i]-u*a.dy[i];
                const double nz=factors.g[i]*q.dz[i]-u*a.dz[i];
                // Pull the moving intersection back to the input ray line.
                const double hit=factors.hit[i]*(q.x[i]*(sx-factors.tx[i])+q.y[i]*(sy-factors.ty[i])
                                               +c*(nx*sx+ny*sy+nz));
                local[k].curvature[seed][i]=nx*x+ny*y+nz*h+.5*hit*(x*x+y*y+h*h);
                q.x[i]+=c*(nx+x*hit);
                q.y[i]+=c*(ny+y*hit);
                const double length=sx*q.x[i]+sy*q.y[i];
                local[k].length[seed][i]=length;
                q.dx[i]=mu*q.dx[i]-u*mx+factors.travel[i]*q.x[i];
                q.dy[i]=mu*q.dy[i]-u*my+factors.travel[i]*q.y[i];
                q.dz[i]=mu*q.dz[i]-u*mz-factors.travel[i]*length;
            }
        }
    }
    for (std::size_t j=0;j<vars.size();++j) {
        const auto& v=vars[j];
        auto* xy=columns+j*stride+2*base;
        const auto& g=local[v.face];
        for (int seed=0;seed<3;++seed) {
            const auto* slope=v.distance ? g.length[seed] : g.curvature[seed];
            const double factor=v.distance ? v.distance : v.curvature;
            const auto* dependent=v.dependent<last ? local[v.dependent].curvature[seed] : nullptr;
            for (std::size_t i=0;i<n;++i) {
                double value=factor*slope[i];
                if (dependent) value+=v.response*dependent[i];
                if (seed==2) logs[j*rays+base+i]=value;
                else xy[2*i+seed]=value;
            }
        }
    }
    return true;
}
} // namespace om::ordered
