#pragma once
#include "physics.h"

// Use baseline instructions where the compiler leaves the strip scalar.
// Apple Clang, GCC on x86-64 and GCC 14+ on ARM64 already vectorize
// the loop and can interleave multiple groups or use wider vectors.
#if !defined(OPTOMECH_FORCE_SCALAR)
#if defined(__aarch64__) && defined(__ARM_NEON) && \
    (defined(OPTOMECH_FORCE_SIMD) || (!defined(__APPLE__) && (__GNUC__ < 14 || defined(__clang__))))
#include <arm_neon.h>
#define OM_ORDERED_NEON
#elif (defined(_M_X64) || defined(__SSE2__)) && \
      (defined(_MSC_VER) || (defined(__clang__) && !defined(__APPLE__)) || defined(OPTOMECH_FORCE_SIMD))
#include <emmintrin.h>
#define OM_ORDERED_SSE2
#elif defined(OPTOMECH_FORCE_SIMD)
#error No double-precision SIMD backend available
#endif
#endif

#if defined(OM_ORDERED_NEON) || defined(OM_ORDERED_SSE2)
#define OM_ORDERED_PACKED
namespace om::ordered::simd {
struct Mask {
#ifdef OM_ORDERED_NEON
    uint64x2_t bits;
    friend Mask operator&(Mask a, Mask b) { return {vandq_u64(a.bits,b.bits)}; }
    friend Mask operator|(Mask a, Mask b) { return {vorrq_u64(a.bits,b.bits)}; }
    friend Mask operator!(Mask a) { return {veorq_u64(a.bits,vdupq_n_u64(~0ULL))}; }
    bool any() const { return (vgetq_lane_u64(bits,0) | vgetq_lane_u64(bits,1)) != 0; }
#else
    __m128d bits;
    friend Mask operator&(Mask a, Mask b) { return {_mm_and_pd(a.bits,b.bits)}; }
    friend Mask operator|(Mask a, Mask b) { return {_mm_or_pd(a.bits,b.bits)}; }
    friend Mask operator!(Mask a) { return {_mm_xor_pd(a.bits,_mm_castsi128_pd(_mm_set1_epi32(-1)))}; }
    bool any() const { return _mm_movemask_pd(bits)!=0; }
#endif
};

struct Pair {
    Pair() = default;
#ifdef OM_ORDERED_NEON
    float64x2_t v;
    Pair(double x) : v(vdupq_n_f64(x)) {}
    Pair(float64x2_t x) : v(x) {}
    static Pair load(const double* p) { return vld1q_f64(p); }
    void store(double* p) const { vst1q_f64(p,v); }
    friend Pair operator+(Pair a, Pair b) { return vaddq_f64(a.v,b.v); }
    friend Pair operator-(Pair a, Pair b) { return vsubq_f64(a.v,b.v); }
    friend Pair operator*(Pair a, Pair b) { return vmulq_f64(a.v,b.v); }
    friend Pair operator/(Pair a, Pair b) { return vdivq_f64(a.v,b.v); }
    friend Pair operator-(Pair a) { return vnegq_f64(a.v); }
    friend Pair sqrt(Pair a) { return vsqrtq_f64(a.v); }
    friend Pair abs(Pair a) { return vabsq_f64(a.v); }
    friend Mask operator>(Pair a, Pair b) { return {vcgtq_f64(a.v,b.v)}; }
    friend Mask operator>=(Pair a, Pair b) { return {vcgeq_f64(a.v,b.v)}; }
    friend Pair choose(Mask m, Pair a, Pair b) { return vbslq_f64(m.bits,a.v,b.v); }
#else
    __m128d v;
    Pair(double x) : v(_mm_set1_pd(x)) {}
    Pair(__m128d x) : v(x) {}
    static Pair load(const double* p) { return _mm_loadu_pd(p); }
    void store(double* p) const { _mm_storeu_pd(p,v); }
    friend Pair operator+(Pair a, Pair b) { return _mm_add_pd(a.v,b.v); }
    friend Pair operator-(Pair a, Pair b) { return _mm_sub_pd(a.v,b.v); }
    friend Pair operator*(Pair a, Pair b) { return _mm_mul_pd(a.v,b.v); }
    friend Pair operator/(Pair a, Pair b) { return _mm_div_pd(a.v,b.v); }
    friend Pair operator-(Pair a) { return _mm_xor_pd(a.v,_mm_set1_pd(-0.)); }
    friend Pair sqrt(Pair a) { return _mm_sqrt_pd(a.v); }
    friend Pair abs(Pair a) { return _mm_andnot_pd(_mm_set1_pd(-0.),a.v); }
    friend Mask operator>(Pair a, Pair b) { return {_mm_cmpgt_pd(a.v,b.v)}; }
    friend Mask operator>=(Pair a, Pair b) { return {_mm_cmpge_pd(a.v,b.v)}; }
    friend Pair choose(Mask m, Pair a, Pair b) {
        return _mm_or_pd(_mm_and_pd(m.bits,a.v),_mm_andnot_pd(m.bits,b.v));
    }
#endif
    friend Mask operator<(Pair a, Pair b) { return b>a; }
    friend Mask operator<=(Pair a, Pair b) { return b>=a; }
};

// Supply harmless denominators for inactive lanes before evaluating the
// quotient. In particular, a plane has zero quadratic coefficient.
OM_RAY_INLINE Pair root_ratio(Pair numerator, Pair denominator) {
    const auto valid = abs(denominator)>0.;
    return choose(valid,numerator/choose(valid,denominator,1.),physics::Infinity);
}
} // namespace om::ordered::simd
#endif
