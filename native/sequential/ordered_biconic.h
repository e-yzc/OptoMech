#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace om::ordered {
// Optiland's BiconicGeometry adds two independent conic sags. Even when
// the radii agree, combining them under one radical changes off-axis sag.
struct Biconic {
    struct Meridian {
        double c, a; // curvature and (1 + conic) * curvature^2

        Meridian(double curvature, double conic)
            : c(curvature), a((1+conic)*c*c) {}

        double root(double x) const { return std::sqrt(std::max(0.,1-a*x*x)); }
        double sag(double x) const { return c*x*x/(1+root(x)); }
        double slope(double x) const { return c*x/std::max(1e-15,root(x)); }

        bool domain(double x,double dx,double& lo,double& hi) const {
            if (a<=0.) return true;
            const double limit=1/std::sqrt(a);
            if (!dx) return std::abs(x)<=limit;
            auto [u,v]=std::minmax({(-limit-x)/dx,(limit-x)/dx});
            lo=std::max(lo,u);
            hi=std::min(hi,v);
            return lo<=hi;
        }
    };
    Meridian x,y;

    double intersect(double px,double py,double pz,double dx,double dy,double dz) const {
        constexpr double none=std::numeric_limits<double>::infinity();
        double lo=-1e-10, limit=none;
        if (!x.domain(px,dx,lo,limit) || !y.domain(py,dy,lo,limit)) return none;
        auto residual=[&](double t) { return pz+t*dz-x.sag(px+t*dx)-y.sag(py+t*dy); };
        auto slope_x=[&](double t) { return x.slope(px+t*dx)*dx; };
        auto slope_y=[&](double t) { return y.slope(py+t*dy)*dy; };

        // Each meridian's slope is monotone on its real domain. Bound
        // d(z-sag)/dt on each subinterval to avoid jumping past a nearer
        // crossing. Once monotone, use Newton steps inside the bracket.
        int budget=256;
        auto first=[&](auto&& self,double a,double b,double fa,double fb,int depth)->double {
            if (--budget<0) return none;
            auto [sx0,sx1]=std::minmax({slope_x(a),slope_x(b)});
            auto [sy0,sy1]=std::minmax({slope_y(a),slope_y(b)});
            const double low=dz-sx1-sy1, high=dz-sx0-sy0;
            if (fa==0) return a;
            if (low<0 && high>0 && depth<52) {
                // The entire interval is unreachable from the left endpoint.
                if ((fa>0 && fa+low*(b-a)>0) || (fa<0 && fa+high*(b-a)<0)) return none;
                const double m=a+(b-a)*.5, fm=residual(m);
                const double t=self(self,a,m,fa,fm,depth+1);
                return t!=none ? t : self(self,m,b,fm,fb,depth+1);
            }
            if (fb==0) return b;
            if ((fa>0)==(fb>0)) return none;
            double t=a;
            for (int j=0; j<64; ++j) {
                const double f=residual(t);
                if (std::abs(f)<=1e-13*(1+std::abs(pz+t*dz))) return t;
                if ((fa>0)==(f>0)) a=t;
                else b=t;
                const double slope=dz-slope_x(t)-slope_y(t);
                const double next=slope ? t-f/slope : a;
                t=next>a && next<b ? next : a+(b-a)*.5;
            }
            return none;
        };
        // Plane intercept gives a natural initial range even for an
        // unbounded hyperbolic face. Extend only inside the real domain.
        double span=1+std::abs(pz)/std::max(.01,std::abs(dz));
        while (budget>0) {
            const double hi=std::min(limit,lo+span);
            const double t=first(first,lo,hi,residual(lo),residual(hi),0);
            if (t!=none || hi==limit) return t;
            lo=hi;
            span*=2;
        }
        return none;
    }
};
}
