#include "mechanics/attach.h"
#include "wave/beam_phase.h"
#include "wave/beam_spatial.h"
#include "wave/field_overlap.h"
#include "core/reduction.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>
#include <stdexcept>

namespace optomech::field {
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr Matrix eye{1.,0.,0.,1.};
inline double square(double x) { return x*x; }
Complex det(const Matrix& m) { return m[0]*m[3] - m[1]*m[2]; }

// A + B Q in detector coordinates, with the same row order as the ray map.
Matrix compose(const Matrix& a, const Matrix& b, const Matrix& q) {
    Matrix m;
    for (int j=0; j<4; ++j)
        m[j] = a[j] + (b[j&2]*q[j%2] + b[(j&2)+1]*q[2+j%2]);
    return m;
}
Matrix block(const Jacobian& m, int i) { return {m[i],m[i+1],m[i+4],m[i+5]}; }
} // namespace

Complex sqrt_det(const Matrix& m) {
    Complex half = .5*(m[0]+m[3]), root = om::principal_root(half*half-det(m));
    return gouy_root(half+root)*gouy_root(half-root);
}

Transfer transfer(const Matrix& Q, const Matrix& A, const Matrix& B, const Matrix& C, const Matrix& D) {
    Matrix m = compose(A,B,Q);
    Complex d = det(m);
    double size = 0;
    for (auto z : m) size = std::max(size,std::abs(z));
    size *= size;
    if (!std::isfinite(size) || !std::isfinite(std::abs(d)) || !(std::abs(d) > 1e-12*size))
        return {Q,m,0.,false};
    Matrix inv{m[3],-m[1],-m[2],m[0]};
    for (auto& x : inv) x = om::divide(x,d);
    Matrix q = compose({},compose(C,D,Q),inv);
    q[1] = q[2] = (q[1]+q[2])*.5;
    return {q,m,om::divide(1.,sqrt_det(m)),true};
}

Widths widths(const Launch& l, double path) {
    const double hi_angle = l.wavelength_mm/(pi*overlap_spacing*l.spacing);
    const double lo = l.angle ? std::min(1.5*l.w0,hi_angle) : overlap_spacing*l.spacing;
    const double hi = l.angle ? hi_angle : std::max(l.w ? .5*l.w : .15*l.flat,lo);
    const double distance = l.angle ? std::abs(path-l.z_waist) : path;
    return {std::clamp(std::sqrt(l.wavelength_mm*distance/pi),lo,hi),lo,hi};
}

double footprint(const Launch& l, double width) {
    return l.angle ? l.wavelength_mm/(pi*width) : width;
}

Start beamlet_start(const Launch& l, double width, double x, double y, double area) {
    const double k = 2*pi/l.wavelength_mm;
    const Complex q(l.angle ? 0 : l.curvature, 2/(k*width*width));
    const Matrix Q{q,0.,0.,q};
    const double r2 = x*x+y*y;
    if (!l.angle) {
        if (l.w && !(width < l.w))
            throw std::invalid_argument("beamlets do not fit the beam: too few rays");
        return {l.w ? area*std::exp(-r2/(square(l.w)-square(width))) : area,Q};
    }
    if (!(width > l.w0)) throw std::invalid_argument("beamlets narrower than the waist: too few rays");
    const double theta = 2/k*std::sqrt(1/square(l.w0)-1/square(width));
    const double dz = -l.z_waist, pz = std::sqrt(1-r2), cube = pz*pz*pz;
    const Matrix B{dz*(1/pz+x*x/cube),dz*(x*y/cube),dz*(x*y/cube),dz*(1/pz+y*y/cube)};
    auto plane = transfer(Q,eye,B,{},eye);
    return {area*std::exp(-r2/square(theta))*plane.factor,plane.Q};
}

// Check the principal directions of both real and imaginary curvature. An
// exactly diagonal form must keep axis directions even at a line focus.
double tilt_error(const Matrix& q, double px, double py, double k) {
    const double p = std::sqrt(px*px+py*py);
    auto error = [&](double x, double y) {
        const Complex value = q[0]*(x*x) + q[1]*(2*x*y) + q[3]*(y*y);
        const double c = std::abs(value.real());
        const double w = std::sqrt(2/(k*std::max(value.imag(),1e-30)));
        return k*(p*w*w*w*c*c/2 + w*w*w*w*c*c*c/8);
    };
    auto axes = [&](double gap, double off) {
        if (off == 0) return std::max(error(1,0),error(0,1));
        const double theta = std::atan2(2*off,gap)/2;
        const double x = std::cos(theta), y = std::sin(theta);
        return std::max(error(x,y),error(-y,x));
    };
    return std::max(axes(q[0].imag()-q[3].imag(),q[1].imag()),
                    axes(q[0].real()-q[3].real(),q[1].real()));
}

// Measure second-order departure from the linear ray map in the launch
// beamlet's phase-space ellipse, taking the worst surviving neighbour.
double spread_error(const Matrix& q, double k, double reach, const double* unit, std::size_t count) {
    const double a=q[0].imag(), b=q[1].imag(), c=q[3].imag(), d=a*c-b*b;
    const double r=reach*reach;
    double largest=0;
    for (std::size_t i=0; i<count; ++i, unit+=4) {
        const double x=unit[0]*r, y=unit[1]*r;
        const double u=unit[2]*r-(q[0].real()*x+q[1].real()*y);
        const double v=unit[3]*r-(q[1].real()*x+q[3].real()*y);
        double t = a*x*x + 2*b*x*y + c*y*y + (c*u*u-2*b*u*v+a*v*v)/d;
        largest=std::max(largest,t);
    }
    return std::sqrt(2*k*largest)/3;
}

Candidate candidate(const Launch& l, const TrialRay& row, double width, double k,
                    const double* unit, std::size_t neighbours) {
    Candidate ray;
    ray.launch = beamlet_start(l,width,row.x,row.y,row.area);
    auto& m=row.J;
    ray.detector = transfer(ray.launch.Q,block(m,0),block(m,2),block(m,8),block(m,10));
    ray.detector.regular &= !row.kinked;
    ray.spread = row.kinked || !neighbours ? 0 : spread_error(ray.launch.Q,k,footprint(l,width),unit,neighbours);
    return ray;
}

namespace {
// Partial pivoting on a local ray map. Missing or collapsed maps contribute
// no second-order estimate, as do samples absent from this detector path.
bool inverse(Jacobian a, Jacobian& b) {
    b={1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    for (int j=0; j<4; ++j) {
        int p=j;
        for (int i=j+1; i<4; ++i)
            if (std::abs(a[4*i+j])>std::abs(a[4*p+j])) p=i;
        if (p != j)
            for (auto* m : {&a,&b})
                for (int k=0; k<4; ++k) std::swap((*m)[4*p+k],(*m)[4*j+k]);
        double d=a[4*j+j];
        if (!std::isfinite(d) || d==0) return false;
        for (auto* m : {&a,&b})
            for (int k=0; k<4; ++k) (*m)[4*j+k]/=d;
        for (int i=0; i<4; ++i) if (i!=j) {
            double f=a[4*i+j];
            for (auto* m : {&a,&b})
                for (int k=0; k<4; ++k) (*m)[4*i+k]-=f*(*m)[4*j+k];
        }
    }
    return true;
}

Vector apply_map(const Jacobian& m, const Vector& v) {
    Vector u{};
    for (int i=0; i<4; ++i)
        for (int j=0; j<4; ++j) u[i]+=m[i*4+j]*v[j];
    return u;
}

std::vector<double> candidates(const Launch& l, double path) {
    auto [guess,lo,hi]=widths(l,path);
    std::vector<double> grid{guess};
    if (hi>lo) {
        grid.push_back(lo);
        const double step=(std::log10(hi)-std::log10(lo))/(width_count-1);
        for (int i=1; i<width_count-1; ++i) grid.push_back(std::pow(10.,std::log10(lo)+i*step));
        grid.push_back(hi);
    }
    std::sort(grid.begin(),grid.end());
    grid.erase(std::unique(grid.begin(),grid.end()),grid.end());
    if (l.angle) std::reverse(grid.begin(),grid.end());
    return grid;
}
} // namespace

Beam attach(const Launch& l, const Source& source, const Crossings& crossings) {
    using Key = std::tuple<std::size_t,physics::I,int>;
    Beam beam;
    beam.k=2*pi/l.wavelength_mm;
    std::map<Key,int> index;
    for (const auto& crossing : crossings) {
        const auto& hit=*crossing.hit;
        if (!crossing.valid) { beam.missing+=hit.power; continue; }
        if (!index.emplace(Key{hit.id,hit.optical_path,hit.copy},int(beam.rows.size())).second)
            throw std::invalid_argument("ambiguous beamlet path at detector");
        beam.rows.push_back({&crossing});
    }
    const std::size_t n=beam.rows.size();
    if (n==0) throw std::invalid_argument("no differential ray map at detector");
    const std::size_t count=l.area.size();
    const auto k=std::min<std::size_t>(6,count-1);
    std::vector<std::int32_t> neighbours(count*k);
    om::spatial::nearest(l.sample.data(),count,k,neighbours.data());
    std::vector<std::array<int,6>> links(n);
    for (std::size_t i=0; i<n; ++i) {
        const auto& row=*beam.rows[i].row;
        const auto& hit=*row.hit;
        const auto id=hit.id-source.first_ray;
        if (id>=count || !(row.launch_power>0)) throw std::invalid_argument("invalid beamlet launch");
        links[i].fill(-1);
        for (std::size_t j=0; j<k; ++j) {
            auto nb=neighbours[k*id+j];
            auto found=index.find({source.first_ray+nb, hit.optical_path,hit.copy});
            if (found==index.end()) { beam.edge=true; continue; }
            links[i][j]=found->second;
        }
    }
    // The links now identify each neighbour, including its launch sample.
    // Release both indices before allocating residuals. A crossing already
    // owns the Jacobian, so only the kink flag needs to survive the pass.
    index.clear();
    std::vector<std::int32_t>().swap(neighbours);
    // Reuse the first 8 MiB across trials. Extra rays need just one
    // scratch row and reuse the same global links across every trial.
    constexpr std::size_t capacity = 8*1024*1024/(6*4*sizeof(double));
    const std::size_t cached=std::min(n,capacity);
    std::vector<unsigned char> kinked(cached+1);
    std::vector<double> residuals((cached+1)*6*4);
    auto prepare = [&](std::size_t i, std::size_t slot) {
        if (slot==cached) {
            kinked[slot]=0;
            std::fill_n(residuals.data()+slot*24,24,0.);
        }
        const auto& row=*beam.rows[i].row;
        const auto& hit=*row.hit;
        const auto id=hit.id-source.first_ray;
        Jacobian inv;
        bool regular=inverse(row.J,inv);
        for (std::size_t j=0; j<k; ++j) {
            if (links[i][j]<0) continue;
            const auto& other=*beam.rows[links[i][j]].row->hit;
            const auto nb=other.id-source.first_ray;
            Vector delta=apply_map(row.J,{l.pos[3*nb]-l.pos[3*id],l.pos[3*nb+1]-l.pos[3*id+1],
                                        l.dir[3*nb]-l.dir[3*id],l.dir[3*nb+1]-l.dir[3*id+1]});
            kinked[slot] |= !(std::abs(delta[2])<=1 && std::abs(delta[3])<=1);
            double d2=square(l.sample[2*nb]-l.sample[2*id])+square(l.sample[2*nb+1]-l.sample[2*id+1]);
            if (!regular || !(d2>0)) continue;
            Vector err=apply_map(inv,{other.x-hit.x-delta[0],other.y-hit.y-delta[1],
                                      other.dir[0]-hit.dir[0]-delta[2],other.dir[1]-hit.dir[1]-delta[3]});
            if (std::all_of(err.begin(),err.end(),[](double e){return std::isfinite(e);}))
                for (int k=0; k<4; ++k) residuals[(slot*6+j)*4+k]=err[k]/std::max(d2,1e-300);
        }
    };
    for (std::size_t i=0; i<cached; ++i) prepare(i,i);
    double total=reduction::sum(0,n,[&](auto i){return beam.rows[i].row->hit->power;});
    double path=reduction::sum(0,n,[&](auto i) {
        const auto& h=*beam.rows[i].row->hit;
        return (total>0 ? h.power : 1.)*(h.opl-l.opl[h.id-source.first_ray]);
    })/(total>0 ? total : n);
    std::vector<Matrix> M(n);
    std::vector<unsigned char> regular(n);
    auto read = [&](std::size_t i) {
        const auto& row=*beam.rows[i].row;
        const auto& hit=*row.hit;
        const auto id=hit.id-source.first_ray;
        if (i>=cached) prepare(i,cached);
        return TrialRay{l.sample[2*id],l.sample[2*id+1],l.area[id],total>0 ? hit.power/total : 1./n,
                        hit.dir[0],hit.dir[1],row.J,bool(kinked[std::min(i,cached)])};
    };
    auto write = [&](std::size_t i,const Candidate& trial) {
        auto& b=beam.rows[i];
        regular[i]=trial.detector.regular;
        M[i]=trial.detector.M;
        b.Q=trial.detector.Q;
        b.c=trial.launch.amp*trial.detector.factor*std::sqrt(b.row->hit->power/b.row->launch_power);
    };
    auto residual = [&](std::size_t i) { return residuals.data()+std::min(i,cached)*6*4; };
    auto best=select_width(l,n,read,write,candidates(l,std::max(0.,path)),residual,6);
    std::vector<double>().swap(residuals);
    if (std::find(regular.begin(),regular.end(),0)!=regular.end())
        throw std::invalid_argument("degenerate beamlet map at detector");
    beam.width=best.width;
    beam.spread_error=best.spread;
    beam.tilt_error=best.tilt;
    if (beam.edge) {
        beam.launch_c.reserve(count);
        beam.launch_Q.reserve(count);
        for (std::size_t i=0; i<count; ++i) {
            auto start=beamlet_start(l,beam.width,l.sample[2*i],l.sample[2*i+1],l.area[i]);
            beam.launch_c.push_back(start.amp);
            beam.launch_Q.push_back(start.Q);
        }
    }
    apply_phase(l,source,beam,M,links);
    return beam;
}
}
