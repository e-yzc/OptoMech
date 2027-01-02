#include "wave/polarization.h"
#include "core/reduction.h"

#include <algorithm>
#include <cmath>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace optomech {
namespace {
double length(const Vec& v) {
    return std::sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
}

Vec across(Vec a, const Vec& direction) {
    const double dot = a[0]*direction[0] + a[1]*direction[1] + a[2]*direction[2];
    for (int j = 0; j < 3; ++j) a[j] -= dot * direction[j];
    return a;
}

Complex parse_complex(const Value& v) {
    if (!v.is_scalar()) throw std::invalid_argument("expected a Jones component");
    auto s = v.scalar;
    s.erase(std::remove(s.begin(), s.end(), ' '), s.end());
    auto number = [](const std::string& value) {
        std::istringstream input(value);
        input.imbue(std::locale::classic());
        double x;
        if (!(input >> x) || !input.eof() || !std::isfinite(x))
            throw std::invalid_argument("invalid Jones component");
        return x;
    };
    if (s.empty() || (s.back() != 'j' && s.back() != 'J')) return number(s);
    s.pop_back();
    std::size_t split = 0;
    for (std::size_t i = 1; i < s.size(); ++i)
        if ((s[i] == '+' || s[i] == '-') && s[i-1] != 'e' && s[i-1] != 'E') split = i;
    auto imag = s.substr(split);
    if (imag.empty() || imag == "+" || imag == "-") imag += "1";
    return {split ? number(s.substr(0, split)) : 0., number(imag)};
}
}

std::pair<double, double> phase_components(double deg) {
    // Preserve exact zeros for linear states on the axes and quarter-wave phase shifts.
    const double a = deg * (3.14159265358979323846 / 180);
    double c = std::cos(a), s = std::sin(a);
    if (std::fmod(deg, 90) == 0) return {std::round(c), std::round(s)};
    return {c, s};
}

std::optional<Jones> source_polarization(const Value& spec) {
    if (spec.is_scalar() && spec.text() == "unpolarized") return {};
    spec.keys({"linear_deg", "circular", "jones"});
    if (spec.fields.size() != 1) throw std::invalid_argument("expected a single source polarization");
    if (spec.has("linear_deg")) {
        double deg = spec.get("linear_deg").number();
        if (std::abs(deg) > 1e9) throw std::invalid_argument("polarization angle exceeds 1e9");
        auto [c,s] = phase_components(deg);
        return Jones{c, s};
    }
    if (spec.has("circular")) {
        auto hand = spec.get("circular").text();
        if (hand != "right" && hand != "left") throw std::invalid_argument("circular must be right or left");
        double r = 1/std::sqrt(2.);
        return Jones{r, Complex(0, hand == "right" ? -r : r)};
    }
    const auto& items = spec.get("jones").list();
    if (items.size() != 2) throw std::invalid_argument("expected two Jones components");
    Complex x = parse_complex(items[0]), y = parse_complex(items[1]);
    double norm = std::hypot(std::abs(x), std::abs(y));
    if (!(norm > 0 && std::isfinite(norm))) throw std::invalid_argument("invalid Jones vector");
    return Jones{x/norm, y/norm};
}

std::pair<Vec, Vec> launch_basis(const Vec& direction, const Frame& frame, bool reciprocal) {
    if (reciprocal) {
        // Invert detector_jones on the forward Gaussian hemisphere. The shortest
        // rotation from z to d takes transverse u to u - (u.d)(z+d)/(1+z.d).
        const Vec& z = frame[2];
        auto dot = [&](const Vec& v) {
            return v[0]*direction[0] + v[1]*direction[1] + v[2]*direction[2];
        };
        const double denom = 1 + dot(z);
        auto rotate = [&](Vec u) {
            const double a = dot(u) / denom;
            for (int i = 0; i < 3; ++i) u[i] -= a * (z[i] + direction[i]);
            return u;
        };
        return {rotate(frame[0]), rotate(frame[1])};
    }
    Vec x = across(frame[0], direction);
    const double sine = length(x);
    if (sine < 1e-6) {
        // Looking along local x, use the transverse projection of y instead.
        Vec y = across(frame[1], direction);
        const double yn = length(y);
        for (double& v : y) v /= yn;
        x = cross(y, direction);
    } else {
        for (double& v : x) v /= sine;
    }
    return {x, cross(direction, x)};
}

void polarize_launch(Scene& scene, const std::vector<bool>& selected) {
    using om::transport::Ray;
    std::vector<Ray> rows;
    std::size_t n = scene.rays.size();
    for (const auto& s : scene.sources)
        if (!s.polarization && (selected.empty() || selected.at(s.first_ray))) n += s.count;
    if (n > 5000000) throw std::invalid_argument("too many polarized rays");
    rows.reserve(n);
    for (const auto& s : scene.sources) {
        if (!selected.empty() && !selected.at(s.first_ray)) {
            for (std::size_t i = s.first_ray; i < s.first_ray + s.count; ++i)
                rows.emplace_back(scene.rays.at(i)).id = physics::I(i);
            continue;
        }
        auto frame = frame_from_axis(s.axis);
        // Two orthogonal, mutually incoherent copies for unpolarized light.
        for (int copy = 0; copy < (s.polarization ? 1 : 2); ++copy) {
            Jones j = s.polarization.value_or(copy ? Jones{0.,1.} : Jones{1.,0.});
            for (std::size_t i = s.first_ray; i < s.first_ray + s.count; ++i) {
                auto& r = rows.emplace_back(scene.rays.at(i));
                r.id = physics::I(i);
                r.copy = std::int8_t(copy);
                if (!s.polarization) r.power *= .5;
                auto basis = launch_basis(r.dir, frame, s.reciprocal_basis);
                auto field = [&](int k) { return j[0]*basis.first[k] + j[1]*basis.second[k]; };
                Complex a = field(0), b = field(1), c = field(2);
                r.field = {a.real(), a.imag(), b.real(), b.imag(), c.real(), c.imag()};
            }
        }
    }
    scene.rays = std::move(rows);
}

std::array<double, 4> pbs_shares(double et, double er) {
    const double rp = std::isinf(er) ? 0 : std::isinf(et) ? 1/er : (et-1)/(et*er-1);
    const double tp = 1-rp, ts = std::isinf(et) ? 0 : tp/et;
    return {ts, tp, 1-ts, rp};
}

Jones detector_jones(const std::array<Complex, 3>& field, const Vec& d) {
    // Shortest rotation to the nearer detector normal. Dropping z alone
    // would change lengths and orthogonality at oblique incidence.
    Complex a = ((d[2] >= 0 ? 1. : -1.) / (1 + std::abs(d[2]))) * field[2];
    return {field[0] - d[0]*a, field[1] - d[1]*a};
}

Jones detector_jones(const om::transport::Hit& hit, const om::transport::Packed& packed) {
    physics::View<const double, 2> sf{packed.sf.data(), {physics::I(packed.names.size()), physics::NF}};
    auto [a,b,c,d,e,f] = hit.field;
    auto [rx,ry,rz] = physics::local(hit.surface, a,c,e, sf);
    auto [ix,iy,iz] = physics::local(hit.surface, b,d,f, sf);
    return detector_jones({Complex(rx,ix), Complex(ry,iy), Complex(rz,iz)}, hit.dir);
}

Vec ray_stokes(const Jones& j) {
    double x = std::abs(j[0]), y = std::abs(j[1]), p = x*x + y*y;
    if (!(p > 0)) return {};
    Complex xy = j[0]*std::conj(j[1]);
    return {(x*x-y*y)/p, 2*xy.real()/p, 2*xy.imag()/p};
}

// Independent rays add in power, including the two copies of unpolarized light.
// Preserve pairwise power summation and ordered vector sums without a per-ray buffer.
template<class Power, class Field>
static Vec weighted_stokes(std::size_t n, Power power, Field field) {
    Vec out{};
    const double p = reduction::sum(0, n, power);
    if (!(p > 0)) return out;
    for (std::size_t i = 0; i < n; ++i) {
        const Vec s = ray_stokes(field(i));
        for (int k = 0; k < 3; ++k) out[k] += s[k]*power(i);
    }
    for (auto& v : out) v /= p;
    return out;
}

Vec stokes(const std::vector<const om::transport::Hit*>& rows, const om::transport::Packed& packed) {
    return weighted_stokes(rows.size(), [&](auto i) { return rows[i]->power; },
                           [&](auto i) { return detector_jones(*rows[i], packed); });
}

Vec detector_stokes(std::size_t count, const double* power, const Complex* jones) {
    return weighted_stokes(count, [&](auto i) { return power[i]; },
                           [&](auto i) { return Jones{jones[2*i], jones[2*i+1]}; });
}

Ellipse polarization_ellipse(const Vec& s) {
    constexpr double tiny = 1e-9;
    Ellipse out{length(s), {}, {}};
    if (std::hypot(s[0], s[1]) > tiny) {
        double angle = 0.5 * (std::atan2(s[1], s[0]) * (180.0 / 3.14159265358979323846));
        out.angle_deg = angle <= -90 + 1e-12 ? angle + 180 : angle;
    }
    if (out.degree > tiny)
        out.ellipticity = std::tan(0.5 * std::asin(std::clamp(s[2] / out.degree, -1., 1.)));
    return out;
}
} // namespace optomech
