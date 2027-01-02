// One reduction order for standalone traces and the extension.
#include "wave/beam_power.h"
#include "wave/beam_path.h"
#include "wave/beam_spatial.h"
#include "core/parallel.h"
#include "core/reduction.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace optomech::field {
void reduce_pairs(const Beamlets& b, size_t n, const Int* left, const Int* right,
                  size_t pairs, const Int* wide, size_t nw, const unsigned char* small,
                  const unsigned char* selected, const Int* label, size_t m, const Int* support,
                  Complex* acc, size_t slices, size_t workers) {
    // Partition by accumulator row, not by worker, to preserve reduction order.
    om::parallel_for(slices, workers, [&](size_t begin, size_t end) {
        for (size_t s = begin; s < end; ++s) {
            Complex *row = acc + s * (m ? m*m : n);
            auto add = [&](size_t i, size_t j) {
                if ((support && support[i] != support[j]) || !b.near(i, j)) return;
                const Complex o = b.overlap(i, j);
                if (!m) {
                    row[i] += o.real();
                    row[j] += o.real();
                } else {
                    row[label[i] * m + label[j]] += o;
                    row[label[j] * m + label[i]] += std::conj(o);
                }
            };
            for (size_t t = s * pairs / slices; t < (s+1) * pairs / slices; ++t)
                add(left[t], right[t]);
            for (size_t w = s * nw / slices; w < (s+1) * nw / slices; ++w) {
                const size_t i = wide[w];
                for (size_t j = 0; j < n; ++j) {
                    if (j == i || (!small[j] && j < i)) continue;
                    if (selected && !selected[i] && !selected[j]) continue;
                    add(i, j);
                }
            }
            for (size_t i = s * n / slices; i < (s+1) * n / slices; ++i)
                if (!selected || selected[i])
                    row[m ? label[i] * (m+1) : i] += b.overlap(i, i).real();
        }
    });
}

namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double power_cut = 25;
constexpr size_t pair_budget = 32 * 1024 * 1024;

double quantile(std::vector<double>& x) {
    if (x.empty()) return 0;
    std::sort(x.begin(), x.end());
    const double a = .98 * (x.size()-1);
    const auto i = size_t(a);
    const double t = a-i, u = x[i], v = x[std::min(i+1,x.size()-1)];
    return t < .5 ? u + t*(v-u) : v - (1-t)*(v-u);
}
}

// Candidate boxes bound both position and angular separation. Wide beamlets
// and dense clouds are streamed rather than stored as quadratic pair lists.
Candidates candidates(const double* q, const double* p, const double* rq, const double* rp,
                      size_t n, double cutoff, const unsigned char* selected, size_t budget) {
    Candidates out;
    std::vector<double> qr, pr;
    for (size_t i = 0; i < n; ++i)
        if (std::isfinite(rq[i]) && std::isfinite(rp[i])) {
            qr.push_back(rq[i]);
            pr.push_back(rp[i]);
        }
    const double sq = quantile(qr), sp = quantile(pr);
    out.narrow.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out.narrow[i] = rq[i] <= sq && rp[i] <= sp;
        if (!out.narrow[i]) out.wide.push_back(i);
    }
    if (!(sq > 0 && sp > 0)) return out;
    const double cut = std::sqrt(2 * cutoff);
    auto coordinate = [&](size_t i, size_t d) {
        return d < 2 ? q[2*i+d]/(cut*sq) : p[2*i+d-2]/(cut*sp);
    };
    const double inf = std::numeric_limits<double>::infinity();
    double lo[4]{inf,inf,inf,inf}, hi[4]{-inf,-inf,-inf,-inf};
    if (selected)
        for (size_t i = 0; i < n; ++i) if (selected[i])
            for (size_t d = 0; d < 4; ++d) {
                lo[d] = std::min(lo[d],coordinate(i,d)-1);
                hi[d] = std::max(hi[d],coordinate(i,d)+1);
            }
    double low[4]{inf,inf,inf,inf}, high[4]{-inf,-inf,-inf,-inf};
    std::vector<Int> at;
    for (size_t i = 0; i < n; ++i) if (out.narrow[i]) {
        bool keep = true;
        if (lo[0] < inf) for (size_t d = 0; d < 4; ++d)
            keep &= coordinate(i,d) >= lo[d] && coordinate(i,d) <= hi[d];
        if (!keep) continue;
        at.push_back(i);
        for (size_t d = 0; d < 4; ++d) {
            const double x = coordinate(i,d);
            if (!std::isfinite(x)) throw std::invalid_argument("close_pairs needs finite points");
            low[d] = std::min(low[d],x);
            high[d] = std::max(high[d],x);
        }
    }
    if (at.size() < 2) return out;
    size_t axis = 0;
    for (size_t d = 1; d < 4; ++d)
        if (high[d]-low[d] > high[axis]-low[axis]) axis = d;
    std::vector<double> pts(4*at.size());
    std::vector<Int> order(at.size());
    for (size_t i = 0; i < at.size(); ++i)
        for (size_t d = 0; d < 4; ++d) pts[4*i+d] = coordinate(at[i], (axis+d)%4);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](Int i, Int j) { return pts[4*i] < pts[4*j]; });
    const size_t limit = budget / (2*sizeof(Int));
    bool dense = false;
    const size_t count = om::spatial::sweep(pts.data(), at.size(), 4, order.data(), 1.,
        [&](size_t t, Int, Int) { dense = t >= limit; return !dense; });
    if (dense) {
        out.wide.resize(n);
        std::iota(out.wide.begin(),out.wide.end(),0);
        std::fill(out.narrow.begin(),out.narrow.end(),0);
    } else if (count) {
        out.left.reserve(count);
        out.right.reserve(count);
        om::spatial::sweep(pts.data(), at.size(), 4, order.data(), 1., [&](size_t, Int i, Int j) {
            if (!selected || selected[at[i]] || selected[at[j]]) {
                out.left.push_back(at[i]);
                out.right.push_back(at[j]);
            }
            return true;
        });
    }
    return out;
}

// Partition rays by their unique set of pieces, including all arms and both
// copies. Reusing a launch index never creates a second support.
std::vector<Int> launch_support(const Int* ray, const Int* piece, size_t n) {
    std::vector<Int> labels(n);
    if (!n || std::all_of(piece, piece+n, [&](Int p) { return p == piece[0]; })) return labels;
    std::vector<size_t> order(n);
    std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](size_t a, size_t b) {
        return std::tie(ray[a],piece[a]) < std::tie(ray[b],piece[b]);
    });
    std::map<std::vector<Int>,Int> sets;
    std::vector<Int> keys;
    for (size_t i = 0; i < n;) {
        keys.clear();
        const size_t start = i;
        while (i < n && ray[order[i]] == ray[order[start]]) {
            Int key = piece[order[i++]];
            if (keys.empty() || keys.back() != key) keys.push_back(key);
        }
        const Int group = sets.try_emplace(keys, sets.size()).first->second;
        for (size_t j = start; j < i; ++j) labels[order[j]] = group;
    }
    return labels;
}

double port_power(const Complex* gram, size_t m, double power) {
    double each = reduction::sum(0,m,[&](size_t i){return gram[i*(m+1)].real();});
    double held = reduction::sum(0,m*m,[&](size_t i){return gram[i].real();});
    return each > 0 ? power * std::max(held,0.) / each : 0.;
}

double visibility(const Complex* gram, size_t m) {
    if (m < 2) return 0;
    const double total = gram[0].real() + gram[m+1].real();
    return total > 0 ? 2 * std::abs(gram[1]) / total : 0.;
}

// The sharp-support estimate is admissible when the unresolved remainder
// is positive semidefinite within 0.01% of the edge loss. Cholesky on the
// shifted matrix tests that condition without a BLAS or LAPACK dependency.
bool keep_held(const Complex* held, const Complex* resolved, size_t m, double lost) {
    if (!(lost > 0)) return false;
    const double each = reduction::sum(0,m,[&](size_t i){return held[i*(m+1)].real();});
    if (!(each > 0)) return false;
    const double scale = 1 + lost / each;
    std::vector<Complex> lower(m*m);
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            Complex t = held[i*m+j]*scale - resolved[i*m+j];
            for (size_t k = 0; k < j; ++k) t -= lower[i*m+k]*std::conj(lower[j*m+k]);
            if (i == j) {
                const double pivot = t.real() + 1e-4*lost;
                if (!(pivot > 0)) return false;
                lower[i*m+j] = std::sqrt(pivot);
            } else lower[i*m+j] = t / lower[j*m+j].real();
        }
    }
    return true;
}

namespace {
using Matrix = std::vector<Complex>;
using Indices = std::vector<Int>;

// The lowest eigenvalue bounds the widest 1/e radius. A degenerate
// angular bound streams through the wide loop and never culls a pair.
double low(double x, double y, double z) {
    const double high = (x+z+std::hypot(x-z, 2*y))*.5;
    return high > 0 ? (x/high)*z - (y/high)*y : 0;
}

} // namespace

void radii(const Complex* a, double k, double& rq, double& rp) {
    const double u = low(a[0].imag(), a[2].imag(), a[3].imag());
    rq = std::sqrt(2 / (k*std::max(u,1e-30)));
    // The angular spectrum falls as exp(-(k/2) f (-Im Q^-1) f).
    const Complex det = a[0]*a[3] - a[1]*a[2];
    double scale = 0;
    for (size_t i = 0; i < 4; ++i) scale = std::max(scale,std::abs(a[i]));
    double v = 0;
    if (std::abs(det) > 1e-12*scale*scale && std::isfinite(std::abs(det)))
        v = low(-om::divide(a[3],det).imag(), om::divide(a[2],det).imag(), -om::divide(a[0],det).imag());
    rp = v > 0 ? std::sqrt(2 / (k*std::max(v,1e-300))) : std::numeric_limits<double>::infinity();
}

double coherence(double difference, double length, bool lorentzian) {
    const double x = pi * std::abs(difference) / length;
    return std::exp(lorentzian ? -x : -x*x/(4*std::log(2.)));
}

// A small support loses more of its light to blur. Restore relative
// amplitudes here and correct the overall mode normalization only once.
void support_amplitudes(const double* passed, const double* kept, size_t n, double* amplitudes) {
    double total = 0, adjusted = 0;
    for (size_t i = 0; i < n; ++i) {
        amplitudes[i] = kept[i] > 0 ? std::max(1., passed[i]/kept[i]) : 1.;
        total += kept[i];
        adjusted += kept[i]*amplitudes[i];
    }
    for (size_t i = 0; i < n; ++i)
        amplitudes[i] = total > 0 ? std::sqrt(amplitudes[i] * (total/adjusted)) : 1.;
}

namespace {
struct Columns {
    std::vector<double> q, p, rq, rp;
    Matrix Q, c, lin, constant, pol;
    Indices label, support;

    void append(double x, double y, double dx, double dy, const std::array<Complex,4>& curvature,
                Complex amplitude, double opl, double k) {
        q.insert(q.end(),{x,y});
        p.insert(p.end(),{dx,dy});
        Q.insert(Q.end(),curvature.begin(),curvature.end());
        c.push_back(amplitude);
        Complex l[2];
        const auto* a = curvature.data();
        constant.push_back(pair_terms(q.data()+q.size()-2, p.data()+p.size()-2, a, opl, l));
        lin.insert(lin.end(),{l[0],l[1]});
        radii(a,k,rq.emplace_back(),rp.emplace_back());
    }

    Matrix reduce(double k, size_t m, size_t workers) const {
        const size_t n = c.size(), size = m ? m*m : n;
        const size_t slices = std::min<size_t>(32,std::max<size_t>(1,pair_budget/(size*sizeof(Complex))));
        Matrix acc(size*slices);
        auto pairs = candidates(q.data(),p.data(),rq.data(),rp.data(),n,power_cut,nullptr,pair_budget);
        const Beamlets b{q.data(),p.data(),rq.data(),rp.data(),Q.data(),c.data(),lin.data(),constant.data(),
                         pol.empty() ? nullptr : pol.data(),k,power_cut};
        if (pairs.left.size() + n*(pairs.wide.size()+1) < 2048) workers = 1;
        reduce_pairs(b,n,pairs.left.data(),pairs.right.data(),pairs.left.size(),pairs.wide.data(),
                     pairs.wide.size(),pairs.narrow.data(),nullptr,label.data(),m,
                     support.empty() ? nullptr : support.data(),acc.data(),slices,workers);
        for (size_t s = 1; s < slices; ++s)
            for (size_t i = 0; i < size; ++i) acc[i] += acc[s*size+i];
        acc.resize(size);
        return acc;
    }
};

// Evaluate at launch to isolate blur from clipping, independent of errors
// accumulated by the ray map on the way to the detector.
Matrix launch_shares(const Launch& l, const Beam& b, const Indices& rays, size_t workers) {
    Columns cols;
    double offset = std::numeric_limits<double>::infinity();
    for (Int i : rays) offset = std::min(offset,l.opl.at(i));
    for (Int i : rays)
        cols.append(l.pos[3*i],l.pos[3*i+1],l.dir[3*i],l.dir[3*i+1],
                    b.launch_Q.at(i), b.launch_c.at(i),l.opl[i]-offset,b.k);
    return cols.reduce(b.k,0,workers);
}

struct Edges {
    Indices support;
    std::vector<double> factor;
    double lost = 0;
};

Edges clipping(const Launch& l, const Beam& b, const Indices& ray, const Indices& label,
               size_t m, size_t workers) {
    const size_t n = ray.size();
    Edges edges;
    if (!b.edge) return edges;
    edges.support = launch_support(ray.data(),label.data(),n);
    const size_t count = *std::max_element(edges.support.begin(),edges.support.end()) + 1;
    std::vector<Indices> parts(2*count);
    for (size_t i = 0; i < n; ++i) parts[2*edges.support[i]+b.rows[i].row->hit->copy].push_back(i);
    Indices all(l.opl.size());
    std::iota(all.begin(),all.end(),0);
    auto full = launch_shares(l,b,all,workers);
    std::vector<double> held(count), passed(count), lost(m);
    for (size_t t = 0; t < parts.size(); ++t) {
        const auto& at = parts[t];
        if (at.empty()) continue;
        const size_t g = t/2;
        Indices rows;
        for (Int i : at) rows.push_back(ray[i]);
        std::sort(rows.begin(),rows.end());
        rows.erase(std::unique(rows.begin(),rows.end()),rows.end());
        // All copies of a ray start with the same spatial mode. Their
        // polarization shares are already in the transmitted power ratio.
        if (rows.size() == all.size()) continue;
        auto kept = launch_shares(l,b,rows,workers);
        for (Int i : at) {
            const Int r = ray[i];
            const size_t j = std::lower_bound(rows.begin(),rows.end(),r)-rows.begin();
            const auto& row = *b.rows[i].row;
            const double share = row.hit->power / row.launch_power;
            const double launch = full[r].real()*share, retain = kept[j].real()*share;
            passed[g] += launch;
            held[g] += retain;
            lost[label[i]] += launch - retain;
        }
    }
    for (double loss : lost) edges.lost += std::max(loss,0.);
    if (count == 1) {
        edges.support.clear();
        return edges;
    }
    edges.factor.resize(count,1);
    support_amplitudes(passed.data(),held.data(),count,edges.factor.data());
    return edges;
}

Matrix products(const Beam& beam, const Indices& label, size_t m, const Edges& edge, size_t workers) {
    const size_t n = label.size();
    std::array<Columns,2> copies;
    double offset = std::numeric_limits<double>::infinity();
    bool polarized = false;
    for (const auto& b : beam.rows) {
        offset = std::min(offset, b.row->hit->opl);
        polarized |= b.row->pol[0] != Complex{} || b.row->pol[1] != Complex{};
    }
    for (size_t i = 0; i < n; ++i) {
        const auto& b = beam.rows[i];
        const auto& h = *b.row->hit;
        auto& cols = copies.at(h.copy);
        if (polarized) cols.pol.insert(cols.pol.end(),b.row->pol.begin(),b.row->pol.end());
        Complex c = b.c;
        if (!edge.support.empty()) {
            cols.support.push_back(edge.support[i]);
            c *= edge.factor[edge.support[i]];
        }
        cols.label.push_back(label[i]);
        cols.append(h.x,h.y,h.dir[0],h.dir[1],b.Q,c,h.opl-offset,beam.k);
    }
    Matrix out(m*m);
    for (const auto& copy : copies) if (!copy.c.empty()) {
        auto values = copy.reduce(beam.k,m,workers);
        for (size_t i = 0; i < out.size(); ++i) out[i] += values[i];
    }
    for (Complex v : out)
        if (!std::isfinite(std::abs(v))) throw std::invalid_argument("nonfinite field product");
    return out;
}
} // namespace

Port integrate(const Launch& l, const Source& source, const Beam& b, size_t workers, bool need_mode) {
    Port out;
    out.power = b.missing;
    const size_t n = b.rows.size();
    if (!n) return out;
    std::map<Int,Indices> by_path;
    Indices ray(n), label(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& row = *b.rows[i].row;
        ray[i] = Int(row.hit->id) - Int(source.first_ray);
        by_path[row.piece].push_back(i);
    }
    const size_t m = out.paths = by_path.size();
    if (m > 1024 || n*m > (64u << 20)) throw std::invalid_argument("field path budget exceeded");
    std::vector<std::pair<double,Int>> rank;
    auto w = [&](size_t i) { return b.rows[i].row->hit->power; };
    for (const auto& entry : by_path) {
        const auto& ids = entry.second;
        rank.emplace_back(-reduction::sum(0,ids.size(),[&](size_t j){return w(ids[j]);}),entry.first);
    }
    std::sort(rank.begin(),rank.end());
    std::vector<double> delay(m);
    double origin = b.rows.front().row->hit->opl;
    if (source.coherence_mm > 0)
        for (const auto& row : b.rows) origin = std::min(origin,row.row->hit->opl);
    for (size_t a = 0; a < m; ++a) {
        out.path_powers.push_back(-rank[a].first);
        const auto& ids = by_path.at(rank[a].second);
        for (Int i : ids) label[i] = a;
        if (source.coherence_mm > 0 && out.path_powers[a] > 0) {
            delay[a] = reduction::sum(0,ids.size(),[&](size_t j){
                auto i = ids[j];
                return w(i)*(b.rows[i].row->hit->opl-origin);
            }) / out.path_powers[a];
            if (m > 1) {
                const double variance = reduction::sum(0,ids.size(),[&](size_t j){
                    auto i = ids[j];
                    const double d = (b.rows[i].row->hit->opl-origin) - delay[a];
                    return w(i)*d*d;
                }) / out.path_powers[a];
                out.path_spread = std::max(out.path_spread,std::sqrt(variance));
            }
        }
    }
    const double power = reduction::sum(0,n,w);
    out.dark[0]=std::sqrt(power);
    const auto edges = clipping(l,b,ray,label,m,workers);
    // For one path the integrated port power is the transported power.
    // Only a mode normalization or a lost-edge fraction needs its Gram matrix.
    if (m==1 && !need_mode && edges.lost==0) {
        out.carried=power;
        out.power+=power;
        return out;
    }
    auto gram = products(b,label,m,edges,workers);
    if (!edges.support.empty()) {
        auto resolved = products(b,label,m,{},workers);
        if (!keep_held(gram.data(),resolved.data(),m,edges.lost)) gram = std::move(resolved);
    }
    const double each = reduction::sum(0,m,[&](size_t i){return gram[i*(m+1)].real();});
    const double held = reduction::sum(0,m*m,[&](size_t i){return gram[i].real();});
    if (each+edges.lost > 0) out.edge_share = edges.lost/(each+edges.lost);
    if (held > 1e-300 && each > 0) out.mode_power = held * (1+edges.lost/each);
    out.carried = m == 1 ? power : port_power(gram.data(),m,power);
    if (m == 1) {
        out.power += power;
        return out;
    }
    if (source.coherence_mm > 0)
        for (size_t a = 0; a < m; ++a)
            for (size_t c = 0; c < m; ++c)
                gram[a*m+c] *= coherence(delay[a]-delay[c],source.coherence_mm,source.lorentzian);
    out.delay=std::abs(delay[0]-delay[1]);
    out.field_power=reduction::sum(0,m*m,[&](size_t i){ return gram[i].real(); });
    out.power += port_power(gram.data(),m,power);
    out.visibility = visibility(gram.data(),m);
    if (each>0 && gram[0].real()>0) {
        const double scale=std::sqrt(power/each);
        const auto c=reduction::sum<Complex>(0,m,[&](size_t i){return gram[i*m];})/std::sqrt(gram[0].real());
        out.dark={scale*c.real(),scale*c.imag(),scale*std::sqrt(std::max(out.field_power-std::norm(c),0.))};
    }
    return out;
}
} // namespace optomech::field
