#include "wave/fiber_fit.h"
#include "mechanics/attach.h"
#include "wave/beam_mode.h"
#include "bindings/owned.h"
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>
#include <algorithm>

namespace nb = nanobind;
namespace {
using namespace optomech::field;
using om::Array;
using XY = Array<const double,-1,2>;
using Col = Array<const double,-1>;
using Qs = Array<const Complex,-1,2,2>;
using Unit = Array<const double,-1,-1,4>;
using Spec = std::array<double,7>;

Launch spec(const Spec& x) {
    Launch l;
    l.angle=x[0]!=0; l.spacing=x[1]; l.wavelength_mm=x[2]; l.w=x[3];
    l.curvature=x[4]; l.flat=x[5]; l.w0=x[6];
    return l;
}

Matrix read_matrix(Qs q, std::size_t i) {
    return {q(i,0,0),q(i,0,1),q(i,1,0),q(i,1,1)};
}
void write_matrix(om::Owned<Complex>& col, std::size_t i, const Matrix& m) {
    std::copy(m.begin(),m.end(),col.data()+4*i);
}
} // namespace

void bind_attach(nb::module_& m) {
    m.def("fiber_fit", [](XY uv, Col path, Col weight, double wavelength) {
        const auto n=path.size();
        om::check_rows(n,uv,path,weight);
        if (!(wavelength>0)) throw nb::value_error("Expected positive wavelength");
        std::optional<FiberFit> fit;
        {
            nb::gil_scoped_release release;
            std::vector<FiberSample> samples(n);
            for (std::size_t i=0;i<n;++i) samples[i]={uv(i,0),uv(i,1),path(i),weight(i)};
            fit=fiber_fit(samples,wavelength);
        }
        return fit ? nb::make_tuple(fit->rms,fit->share) : nb::make_tuple(nb::none(),1.);
    });
    m.def("beamlet_modes", [](XY q, XY p, Qs Q, Array<const Complex,-1> c, Col opl, double k, double w) {
        const auto n=opl.size();
        om::check_rows(n,q,p,Q,c,opl);
        om::Owned<Complex> out(n,6);
        {
            nb::gil_scoped_release release;
            for (std::size_t i=0; i<n; ++i) {
                const Gaussian ray{{q(i,0),q(i,1)},{p(i,0),p(i,1)},read_matrix(Q,i),c(i),opl(i)};
                const auto modes=mode_terms(ray,w,k,true);
                for (int j=0; j<6; ++j) out[i*6+j]=modes[j];
            }
        }
        return out.array();
    });
    m.attr("BEAMLET_WIDTHS")=width_count;
    m.attr("BEAMLET_OVERLAP")=overlap_spacing;
    m.attr("BEAMLET_TILT_TARGET")=tilt_target;
    m.def("beamlet_widths", [](Spec params, double waist, double path) {
        auto l=spec(params);
        l.z_waist=waist;
        auto w=widths(l,path);
        return nb::make_tuple(w.guess,w.lo,w.hi);
    });
    m.def("beamlet_start", [](Spec params, double waist, XY sample, Col area, double width) {
        const auto n=area.size();
        om::check_rows(n,sample,area);
        auto l=spec(params);
        l.z_waist=waist;
        om::Owned<Complex> amp(n), q(n,4);
        {
            nb::gil_scoped_release release;
            for (std::size_t i=0; i<n; ++i) {
                auto start=beamlet_start(l,width,sample(i,0),sample(i,1),area(i));
                amp[i]=start.amp;
                write_matrix(q,i,start.Q);
            }
        }
        return nb::make_tuple(amp.array(),q.array());
    });
    m.def("beamlet_select", [](Spec params, double waist, XY sample, Col area, Col weight, XY p,
                               Array<const double,-1,4,4> jac, nb::object residuals, Array<const bool,-1> kink,
                               const std::vector<double>& choices) {
        const auto n=area.size();
        if (choices.empty()) throw nb::value_error("Missing beamlet widths");
        om::check_rows(n,sample,area,weight,p,jac,kink);
        // A generator recovers a tile on demand from the global adjacency
        // table. Keep the same score reductions over the entire pupil.
        const bool tiled = PyCallable_Check(residuals.ptr());
        const auto tile = tiled ? std::size_t(4096) : n;
        auto load = [&](std::size_t first) {
            auto count = std::min(n-first,tile);
            Unit data = nb::cast<Unit>(tiled ? residuals(first, first+count) : residuals);
            om::check_rows(count,data);
            return data;
        };
        Unit unit = load(0);
        const auto neighbours = unit.shape(1);
        std::size_t start = 0;
        auto l=spec(params);
        l.z_waist=waist;
        om::Owned<Complex> amp(n), q0(n,4), q(n,4), factor(n);
        om::Owned<bool> regular(n);
        om::Owned<double> spread(n);
        double width;
        {
            nb::gil_scoped_release release;
            auto read = [&](std::size_t i) {
                TrialRay row{sample(i,0),sample(i,1),area(i),weight(i),p(i,0),p(i,1),{},kink(i)};
                std::copy_n(jac.data()+16*i,16,row.J.begin());
                return row;
            };
            auto write = [&](std::size_t i,const Candidate& trial) {
                amp[i]=trial.launch.amp;
                write_matrix(q0,i,trial.launch.Q);
                write_matrix(q,i,trial.detector.Q);
                factor[i]=trial.detector.factor;
                regular[i]=trial.detector.regular;
                spread[i]=trial.spread;
            };
            auto residual = [&](std::size_t i) {
                if (i < start || i >= start+tile) {
                    nb::gil_scoped_acquire acquire;
                    unit = load(i);
                    if (unit.shape(1) != neighbours) throw nb::value_error("Inconsistent neighbour count");
                    start = i;
                }
                return unit.data()+(i-start)*neighbours*4;
            };
            width=select_width(l,n,read,write,choices,residual,neighbours).width;
        }
        return nb::make_tuple(width,amp.array(),q.array(),factor.array(),regular.array(),spread.array(),q0.array());
    });
    m.def("beamlet_transfer", [](Qs Q, Qs A, Qs B, Qs C, Qs D) {
        auto n=Q.shape(0);
        om::check_rows(n,Q,A,B,C,D);
        om::Owned<Complex> q(n,4), factor(n);
        om::Owned<bool> ok(n);
        {
            nb::gil_scoped_release release;
            for (std::size_t i=0; i<n; ++i) {
                auto t=transfer(read_matrix(Q,i),read_matrix(A,i),read_matrix(B,i),read_matrix(C,i),read_matrix(D,i));
                write_matrix(q,i,t.Q);
                factor[i]=t.factor;
                ok[i]=t.regular;
            }
        }
        return nb::make_tuple(q.array(),factor.array(),ok.array());
    });
    m.def("beamlet_tilt", [](Qs q, XY p, double k) {
        auto n=q.shape(0);
        om::check_rows(n,q,p);
        om::Owned<double> out(n);
        for (std::size_t i=0; i<n; ++i) out[i]=tilt_error(read_matrix(q,i),p(i,0),p(i,1),k);
        return out.array();
    });
    m.def("beamlet_spread", [](Unit unit, Qs q, double k, double reach) {
        auto n=q.shape(0), count=unit.shape(1);
        om::check_rows(n,q,unit);
        om::Owned<double> out(n);
        for (std::size_t i=0; i<n; ++i)
            out[i]=count ? spread_error(read_matrix(q,i),k,reach,unit.data()+i*count*4,count) : 0.;
        return out.array();
    });
}
