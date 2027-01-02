#include "core/reduction.h"
#include "tracing/spot.h"
#include <algorithm>
#include <cmath>

namespace optomech {
namespace {
using reduction::sum;

double nz(double x) { return std::copysign(std::max(std::abs(x),1e-12),x); }
double sq(double x) { return x*x; }
}

Spot measure_position(std::size_t n, const double* x, const double* y, const double* w, bool radii) {
    Spot s;
    s.power = sum(0,n,[&](auto i){ return w[i]; });
    if (s.power <= 1e-300) return s;
    for (std::size_t i=0;i<n;++i) {
        s.x += x[i]*w[i]; s.y += y[i]*w[i];
    }
    s.x /= s.power; s.y /= s.power;
    if (radii) {
        s.rms=std::sqrt(sum(0,n,[&](auto i){
            double r2=sq(x[i]-s.x)+sq(y[i]-s.y);
            s.radius=std::max(s.radius,r2);
            return w[i]*r2;
        })/s.power);
        s.radius=std::sqrt(s.radius);
    }
    return s;
}

Direction measure_direction(std::size_t n, const double* d, const double* w, double power, bool slopes) {
    double mx=0, my=0, mz=0, sx=0, sy=0;
    bool forward=false, backward=false;
    for (std::size_t i=0;i<n;++i) {
        const auto* u=d+3*i;
        mx += u[0]*w[i]; my += u[1]*w[i]; mz += u[2]*w[i];
        if (slopes) { sx += (u[0]/nz(u[2]))*w[i]; sy += (u[1]/nz(u[2]))*w[i]; }
        forward |= u[2]>0; backward |= u[2]<0;
    }
    if (slopes) { sx /= power; sy /= power; }
    const double len=std::hypot(mx,my,mz);
    if (len>1e-12*power) { mx/=len; my/=len; mz/=len; }
    else { mx=my=mz=0; }
    return {{mx,my,mz},sx,sy,forward,backward};
}

Spot measure_spot(std::size_t n, const double* x, const double* y, const double* d,
                  const double* w, const double* opl) {
    Spot s=measure_position(n,x,y,w,true);
    if (s.power <= 1e-300) return s;
    const auto direction = measure_direction(n,d,w,s.power,true);
    const auto mx=direction.mean[0], my=direction.mean[1], mz=direction.mean[2];
    s.tilt_x=1000*mx/nz(mz); s.tilt_y=1000*my/nz(mz);
    s.mean_opl=sum(0,n,[&](auto i){return opl[i]*w[i];})/s.power;
    s.divergence=std::sqrt(sum(0,n,[&](auto i){
        const auto* u=d+3*i;
        if (mx==0 && my==0 && mz==0) return w[i]*sq(500*3.14159265358979323846);
        double along=u[0]*mx+u[1]*my+u[2]*mz;
        double sine=std::sqrt(sq(u[0]-along*mx)+sq(u[1]-along*my)+sq(u[2]-along*mz));
        double angle=std::asin(std::min(sine,1.));
        if(along<0) angle=3.14159265358979323846-angle;
        return w[i]*sq(1000*angle);
    })/s.power);
    // The best-focus plane minimizes weighted transverse variance after a shift.
    if (n<2 || (direction.forward && direction.backward)) return s;
    s.collimated=true;
    auto dx=[&](auto i){return d[3*i]/nz(d[3*i+2])-direction.sx;};
    auto dy=[&](auto i){return d[3*i+1]/nz(d[3*i+2])-direction.sy;};
    double denom=sum(0,n,[&](auto i){return w[i]*(sq(dx(i))+sq(dy(i)));});
    constexpr double limit_mm=10000;
    if(denom>1e-18*s.power && (s.divergence/1000)*limit_mm>s.rms) {
        double shift=-sum(0,n,[&](auto i){return w[i]*((x[i]-s.x)*dx(i)+(y[i]-s.y)*dy(i));})/denom;
        if (std::abs(shift)<=limit_mm) {
            s.collimated=false;
            s.shift=shift;
            s.focused_radius=std::sqrt(sum(0,n,[&](auto i){
                return w[i]*(sq(x[i]-s.x+shift*dx(i))+sq(y[i]-s.y+shift*dy(i)));
            })/s.power);
        }
    }
    return s;
}
}
