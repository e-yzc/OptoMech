// Shared coordinates, surface sag and packed table layout. Keep column values in sync with engine/kernels.py.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>

#if defined(_MSC_VER)
#define OM_RAY_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define OM_RAY_INLINE inline __attribute__((always_inline))
#else
#define OM_RAY_INLINE inline
#endif

namespace physics {
using RayField = std::tuple<double, double, double, double, double, double>;
using I = std::int64_t;

inline bool tracked(double a, double b, double c, double d, double e, double f) {
    return a*a + b*b + c*c + d*d + e*e + f*f > 0;
}

// First two Fresnel faces, encoded index + 1 in each ten-bit digit.
inline constexpr int via_radix = 1024;
inline std::array<I, 2> unpack_via(I via) {
    return {via % via_radix - 1, via / via_radix % via_radix - 1};
}

inline I ghost_route(I order, I via, I surface, I base) {
    constexpr I max = std::numeric_limits<I>::max();
    if (order < 0 || order == max)
        throw std::invalid_argument("Invalid ghost order");
    if (order < 2 && surface < base - 1) {
        const I mark = surface + 1, scale = order ? base : 1;
        if (mark > max / scale || via > max - mark * scale)
            throw std::invalid_argument("Ghost route cannot be represented");
        via += mark * scale;
    }
    return via;
}

// A contiguous, non-owning view of one scene. The binding checks the packed
// dimensions and indices before handing views to the per-ray functions.
template <class T, size_t N> struct View {
    T *data;
    std::array<I, N> shape;

    template <typename... Indices> T &operator()(I first, Indices... indices) const {
        static_assert(sizeof...(indices) + 1 == N);
        size_t axis = 1;
        ((first = first * shape[axis++] + indices), ...);
        return data[first];
    }

    View<T, 1> row(I i) const {
        static_assert(N == 2);
        return {data + i * shape[1], {shape[1]}};
    }
};

template <typename Array> auto scene(const Array &array, I g) {
    using T = std::remove_pointer_t<decltype(array.data())>;
    constexpr size_t rank = Array::Config::N - 1;
    std::array<I, rank> shape;
    I offset = g;
    for (size_t i = 0; i < rank; ++i) {
        shape[i] = static_cast<I>(array.shape(i + 1));
        offset *= shape[i];
    }
    return View<T, rank>{array.data() + offset, shape};
}

inline double square(double value) {
    return value * value;
}

inline constexpr I KIND_REFRACT = 0;
inline constexpr I KIND_MIRROR = 1;
inline constexpr I KIND_SPLIT = 2;
inline constexpr I KIND_DETECTOR = 3;
inline constexpr I KIND_MONITOR = 4;
inline constexpr I KIND_IDEAL = 5;
inline constexpr I KIND_ABSORBER = 6;
inline constexpr I KIND_EDGE = 7;
inline constexpr I KIND_FILTER = 8;
inline constexpr I KIND_PHASE = 9;
inline constexpr I KIND_PHASE_R = 10;
inline constexpr I KIND_POLARIZER = 11;
inline constexpr I KIND_WAVEPLATE = 12;
inline constexpr I KIND_FARADAY = 13;
inline constexpr I KIND_PBS = 14;
inline constexpr I O = 0;
inline constexpr I R0 = 3;
inline constexpr I C = 12;
inline constexpr I K1 = 13;
inline constexpr I APRAD = 14;
inline constexpr I STOPRAD = 15;
inline constexpr I EDGE0 = 16;
inline constexpr I EDGE1 = 17;
inline constexpr I REFL = 18;
inline constexpr I TRANS = 19;
inline constexpr I FOCAL = 20;
inline constexpr I AP0 = 21;
inline constexpr I AP1 = 22;
inline constexpr I BR2 = 23;
inline constexpr I WY = 24;
inline constexpr I NORD_MAX = 8;
inline constexpr I PH_M = 25;
inline constexpr I PH_WL0 = 33;
inline constexpr I PH_VORTEX = 34;
inline constexpr I BL_TAN = 35;
inline constexpr I BL_S = 36;
inline constexpr I BL_P = 37;
inline constexpr I BR_L = 35;
inline constexpr I BR_ETA = 36;
inline constexpr I BR_N = 37;
inline constexpr I SPEC = 38;
inline constexpr I POL_C = 42;
inline constexpr I POL_S = 43;
inline constexpr I POL_X = 44;
inline constexpr I PBS_TS = 45;
inline constexpr I PBS_TP = 46;
inline constexpr I PBS_RS = 47;
inline constexpr I PBS_RP = 48;
inline constexpr I PH_AXICON = 49;
inline constexpr I SPEC_P = 50;
inline constexpr I SP_C = 54;
inline constexpr I SP_S = 55;
inline constexpr I PR_W = 56;
inline constexpr I PR_B = 57;
inline constexpr I CY = 58;
inline constexpr I AP_COS = 59;
inline constexpr I EDGE_X = 60;
inline constexpr I EDGE_Y = 61;
inline constexpr I STOP_X = 62;
inline constexpr I STOP_Y = 63;
inline constexpr I NF = 64;
inline constexpr I I_KIND = 0;
inline constexpr I I_SHAPE = 1;
inline constexpr I I_NASPH = 2;
inline constexpr I I_NPOLY = 3;
inline constexpr I I_NPHASE = 4;
inline constexpr I I_NORD = 5;
inline constexpr I I_NSPEC = 6;
inline constexpr I I_BLAZE = 8;
inline constexpr I BRAGG = 2;
inline constexpr I I_NSPEC_P = 9;
inline constexpr I I_SP = 11;
inline constexpr I I_PROF = 12;
inline constexpr I I_NPROF = 13;
inline constexpr I I_TOR = 14;
inline constexpr I I_SPEC_OFFSET = 15;
inline constexpr I NI = 16;
inline constexpr I B_C = 0;
inline constexpr I B_AX = 3;
inline constexpr I B_H = 12;
inline constexpr I B_ROUND = 15;
inline constexpr I B_BORE = 16;
inline constexpr I B_BOREZ = 17;
inline constexpr I B_BOREEND = 18;
inline constexpr I B_BR2 = 19;
inline constexpr I B_FRONT = 20;
inline constexpr I NB = 21;
inline constexpr I X_LO = 0;
inline constexpr I X_HI = 3;
inline constexpr I NX = 6;
inline constexpr I X_FIRST = 0;
inline constexpr I X_COUNT = 1;
inline constexpr I X_SKIP = 2;
inline constexpr I NXI = 3;
inline constexpr I CONTINUES = 0;
inline constexpr I ESCAPED = 1;
inline constexpr I BLOCKED = 2;
inline constexpr I RING = 3;
inline constexpr I EDGE_STOP = 4;
inline constexpr I DETECTED = 5;
inline constexpr I FROM_BEHIND = 6;
inline constexpr I MONITORED = 7;
inline constexpr I ABSORBED = 8;
inline constexpr I SPLIT = 9;
inline constexpr I GHOST = 10;
inline constexpr I EVANESCENT = 11;
inline constexpr I DIFFRACTED = 12;
inline constexpr double Infinity = std::numeric_limits<double>::infinity();
inline constexpr double Pi = 3.141592653589793;
inline constexpr double TwoPi = 6.283185307179586;
inline constexpr double NEWTON_TOL = 1e-09;
inline constexpr I NTAB_COLS = 14;
inline constexpr double BARE = -1.0;
inline constexpr I NT_REFL = 3;
inline constexpr I NT_TRANS = 4;
inline constexpr I NT_WL = 5;
inline constexpr I NT_FILM = 6;
inline constexpr I NT_REFL_P = 12;
inline constexpr I NT_TRANS_P = 13;
inline constexpr I NT_EFF1 = 3;
inline constexpr I NT_EFF2 = 4;
inline constexpr I NT_EFFX = 6;
inline constexpr I NT_FACET = 0;
inline constexpr I ASPHERE_SAMPLES = 64;
inline constexpr I ASPHERE_BISECTIONS = 60;

// Scalar selection and its packed counterpart share the same tie and NaN rules.
inline double choose(bool test, double a, double b) { return test ? a : b; }

inline double larger(double a, double b) {
    // max(a, b) as Python takes it (b where b > a, else a), whatever the target's own max.
    return b > a ? b : a;
}

inline double smaller(double a, double b) {
    // min(a, b): b where b < a, else a.
    return b < a ? b : a;
}

inline std::tuple<double, double, double> local(I k, double x, double y, double z, View<const double, 2> sf) {
    // `local = v @ R` for a direction v (_local_point without the origin).
    return std::make_tuple(x * sf(k, R0) + y * sf(k, R0 + 3) + z * sf(k, R0 + 6),
                           x * sf(k, R0 + 1) + y * sf(k, R0 + 4) + z * sf(k, R0 + 7),
                           x * sf(k, R0 + 2) + y * sf(k, R0 + 5) + z * sf(k, R0 + 8));
}

// Only the ordered tracer owns a private extra sag column. Bench tables
// keep their existing width and polynomial coefficients starting at A4.
inline double quadratic_sag(I k, View<const double, 2> sf) {
    return sf.shape[1] == NF + 1 ? sf(k, NF) : 0.;
}

inline std::tuple<double, double> asphere_terms(I k, double u, View<const double, 2> sf, View<const I, 2> si,
                                                View<const double, 2> sa) {
    double c, k1, root, z, dz, p, a;
    I i;
    // Sag and d(sag)/d(r^2) at u = r^2 (u = x^2 + WY y^2: on a cylinder, x^2).
    std::tie(c, k1) = std::make_tuple(sf(k, C), sf(k, K1));
    root = std::sqrt(larger(1.0 - k1 * c * c * u, 1e-12));
    z = c * u / (1.0 + root);
    dz = c / (2.0 * root);
    if (const double a2 = quadratic_sag(k, sf)) {
        z += a2 * u;
        dz += a2;
    }
    p = u;
    for (i = 0; i < si(k, I_NASPH); i += 1) {
        a = sa(k, i);
        dz = dz + double(i + 2) * a * p;
        p = p * u;
        z = z + a * p;
    }
    return std::make_tuple(z, dz);
}

inline std::tuple<double, double, double> local_point(I k, double x, double y, double z, View<const double, 2> sf) {
    return local(k, x - sf(k, O), y - sf(k, O + 1), z - sf(k, O + 2), sf);
}

inline std::tuple<double, double, double, bool> toroid_terms(I k, double x, double y, View<const double, 2> sf,
                                                             View<const I, 2> si, View<const double, 2> sa) {
    double c, k1, cy, u, zx, du, den, kap, q, s;
    bool ok;
    // A toroidal face's sag at local (x, y), its slopes dz/dx and dz/dy, and whether (x, y) lies on the sheet that
    // is hit. Its profile zx(x) in local x-z (the conic and asphere terms of C, K1) is swept about the axis
    // parallel to local x through z = 1 / CY: at x the face is the circle of signed radius 1 / CY - zx(x) in y-z,
    // so z = zx + kap y^2 / (1 + s), kap = CY / (1 - CY zx), s = sqrt(1 - kap^2 y^2), and dz/dx = zx' / s, dz/dy =
    // kap y / s. CY = 0 is the cylinder of the profile; CY = C on a sphere's profile is that sphere.
    std::tie(c, k1, cy) = std::make_tuple(sf(k, C), sf(k, K1), sf(k, CY));
    u = x * x;
    std::tie(zx, du) = asphere_terms(k, u, sf, si, sa);
    den = 1.0 - cy * zx;
    ok = 1.0 - k1 * c * c * u > 0.0 && den > 0.0;
    kap = cy / (den > 0.0 ? den : 1.0);
    q = 1.0 - kap * kap * y * y;
    ok = ok && q > 0.0;
    s = std::sqrt(larger(q, 1e-12));
    return std::make_tuple(zx + kap * y * y / (1.0 + s), 2.0 * x * du / s, kap * y / s, ok);
}

} // namespace physics
