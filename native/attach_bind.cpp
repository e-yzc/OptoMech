#include "attach.h"
#include "beam_mode.h"
#include "owned.h"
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
                               Array<const double,-1,4,4> jac, Unit unit, Array<const bool,-1> kink,
                               const std::vector<double>& choices) {
        const auto n=area.size();
        if (choices.empty()) throw nb::value_error("Missing beamlet widths");
        om::check_rows(n,sample,area,weight,p,jac,unit,kink);
        auto l=spec(params);
        l.z_waist=waist;
        om::Owned<Complex> amp(n), q0(n,4), q(n,4), factor(n);
        om::Owned<bool> regular(n);
        om::Owned<double> spread(n);
        double width;
        {
            nb::gil_scoped_release release;
            std::vector<TrialRay> rows(n);
            for (std::size_t i=0; i<n; ++i) {
                rows[i]={sample(i,0),sample(i,1),area(i),weight(i),p(i,0),p(i,1),{},kink(i)};
                std::copy_n(jac.data()+16*i,16,rows[i].J.begin());
            }
            auto best=select_width(l,rows,choices,unit.data(),unit.shape(1));
            width=best.width;
            for (std::size_t i=0; i<n; ++i) {
                const auto& trial=best.rays[i];
                amp[i]=trial.launch.amp;
                write_matrix(q0,i,trial.launch.Q);
                write_matrix(q,i,trial.detector.Q);
                factor[i]=trial.detector.factor;
                regular[i]=trial.detector.regular;
                spread[i]=trial.spread;
            }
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
