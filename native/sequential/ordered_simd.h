#pragma once
#include "core/physics.h"

// Use baseline instructions where the compiler leaves the strip scalar.
// Apple Clang, GCC on x86-64 and GCC 14+ on ARM64 already vectorize
// the loop and can interleave multiple groups or use wider vectors.
#if defined(OM_ORDERED_WIDTH) && OM_ORDERED_WIDTH == 256 && defined(__GNUC__) && __GNUC__ >= 14 && !defined(__clang__)
// GCC interleaves independent groups in the AVX2 loop. Explicit packs
// serialize the long chain of square roots and divisions on this path.
#define OM_ORDERED_AUTO_AVX2
#elif defined(OM_ORDERED_WIDTH)
#include <immintrin.h>
#elif !defined(OPTOMECH_FORCE_SCALAR)
#if defined(__aarch64__) && defined(__ARM_NEON) && \
    (defined(OM_TRANSPORT_SIMD) || defined(OPTOMECH_FORCE_SIMD) || (!defined(__APPLE__) && (__GNUC__ < 14 || defined(__clang__))))
#include <arm_neon.h>
#define OM_ORDERED_NEON
#elif (defined(_M_X64) || defined(__SSE2__)) && \
      (defined(OM_TRANSPORT_SIMD) || defined(_MSC_VER) || (defined(__clang__) && !defined(__APPLE__)) || defined(OPTOMECH_FORCE_SIMD))
#include <emmintrin.h>
#define OM_ORDERED_SSE2
#elif defined(OPTOMECH_FORCE_SIMD)
#error No double-precision SIMD backend available
#endif
#endif

#if defined(OM_ORDERED_NEON) || defined(OM_ORDERED_SSE2) || (defined(OM_ORDERED_WIDTH) && !defined(OM_ORDERED_AUTO_AVX2))
#define OM_ORDERED_PACKED
namespace om::ordered::simd {
// Wide types have translation-unit linkage. Only the dispatch wrappers
// exchange data with the baseline code (plain, unaligned double columns).
#if defined(OM_ORDERED_WIDTH)
namespace {
#if OM_ORDERED_WIDTH == 512
using Register = __m512d;
#define OM_PD(op) _mm512_##op##_pd
#elif OM_ORDERED_WIDTH == 256
using Register = __m256d;
#define OM_PD(op) _mm256_##op##_pd
#else
#error Unsupported ordered SIMD width
#endif
#elif defined(OM_ORDERED_SSE2)
using Register = __m128d;
#define OM_PD(op) _mm_##op##_pd
#endif

struct Mask {
#ifdef OM_ORDERED_NEON
    uint64x2_t bits;
    friend Mask operator&(Mask a, Mask b) { return {vandq_u64(a.bits,b.bits)}; }
    friend Mask operator|(Mask a, Mask b) { return {vorrq_u64(a.bits,b.bits)}; }
    friend Mask operator!(Mask a) { return {veorq_u64(a.bits,vdupq_n_u64(~0ULL))}; }
    bool any() const { return (vgetq_lane_u64(bits,0) | vgetq_lane_u64(bits,1)) != 0; }
#elif defined(OM_ORDERED_WIDTH) && OM_ORDERED_WIDTH == 512
    __mmask8 bits;
    friend Mask operator&(Mask a, Mask b) { return {__mmask8(a.bits & b.bits)}; }
    friend Mask operator|(Mask a, Mask b) { return {__mmask8(a.bits | b.bits)}; }
    friend Mask operator!(Mask a) { return {__mmask8(~a.bits)}; }
    bool any() const { return bits!=0; }
#else
    Register bits;
    friend Mask operator&(Mask a, Mask b) { return {OM_PD(and)(a.bits,b.bits)}; }
    friend Mask operator|(Mask a, Mask b) { return {OM_PD(or)(a.bits,b.bits)}; }
#ifdef OM_ORDERED_SSE2
    friend Mask operator!(Mask a) { return {_mm_xor_pd(a.bits,_mm_castsi128_pd(_mm_set1_epi32(-1)))}; }
#else
    friend Mask operator!(Mask a) { return {_mm256_xor_pd(a.bits,_mm256_castsi256_pd(_mm256_set1_epi32(-1)))}; }
#endif
    bool any() const { return OM_PD(movemask)(bits)!=0; }
#endif
};

struct Pack {
    Pack() = default;
#ifdef OM_ORDERED_NEON
    float64x2_t v;
    Pack(double x) : v(vdupq_n_f64(x)) {}
    Pack(float64x2_t x) : v(x) {}
    static Pack load(const double* p) { return vld1q_f64(p); }
    void store(double* p) const { vst1q_f64(p,v); }
    friend Pack operator+(Pack a, Pack b) { return vaddq_f64(a.v,b.v); }
    friend Pack operator-(Pack a, Pack b) { return vsubq_f64(a.v,b.v); }
    friend Pack operator*(Pack a, Pack b) { return vmulq_f64(a.v,b.v); }
    friend Pack operator/(Pack a, Pack b) { return vdivq_f64(a.v,b.v); }
    friend Pack operator-(Pack a) { return vnegq_f64(a.v); }
    friend Pack sqrt(Pack a) { return vsqrtq_f64(a.v); }
    friend Pack abs(Pack a) { return vabsq_f64(a.v); }
    friend Mask operator>(Pack a, Pack b) { return {vcgtq_f64(a.v,b.v)}; }
    friend Mask operator>=(Pack a, Pack b) { return {vcgeq_f64(a.v,b.v)}; }
    friend Pack choose(Mask m, Pack a, Pack b) { return vbslq_f64(m.bits,a.v,b.v); }
#else
    Register v;
    Pack(double x) : v(OM_PD(set1)(x)) {}
    Pack(Register x) : v(x) {}
    static Pack load(const double* p) { return OM_PD(loadu)(p); }
    void store(double* p) const { OM_PD(storeu)(p,v); }
    friend Pack operator+(Pack a, Pack b) { return OM_PD(add)(a.v,b.v); }
    friend Pack operator-(Pack a, Pack b) { return OM_PD(sub)(a.v,b.v); }
    friend Pack operator*(Pack a, Pack b) { return OM_PD(mul)(a.v,b.v); }
    friend Pack operator/(Pack a, Pack b) { return OM_PD(div)(a.v,b.v); }
    friend Pack sqrt(Pack a) { return OM_PD(sqrt)(a.v); }
#if defined(OM_ORDERED_WIDTH) && OM_ORDERED_WIDTH == 512
    // Use integer bit operations available in AVX-512F, without assuming DQ.
    friend Pack operator-(Pack a) {
        return _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(a.v),_mm512_castpd_si512(_mm512_set1_pd(-0.))));
    }
    friend Pack abs(Pack a) {
        return _mm512_castsi512_pd(_mm512_andnot_si512(_mm512_castpd_si512(_mm512_set1_pd(-0.)),_mm512_castpd_si512(a.v)));
    }
    friend Mask operator>(Pack a, Pack b) { return {_mm512_cmp_pd_mask(a.v,b.v,_CMP_GT_OQ)}; }
    friend Mask operator>=(Pack a, Pack b) { return {_mm512_cmp_pd_mask(a.v,b.v,_CMP_GE_OQ)}; }
    friend Pack choose(Mask m, Pack a, Pack b) { return _mm512_mask_blend_pd(m.bits,b.v,a.v); }
#else
    friend Pack operator-(Pack a) { return OM_PD(xor)(a.v,OM_PD(set1)(-0.)); }
    friend Pack abs(Pack a) { return OM_PD(andnot)(OM_PD(set1)(-0.),a.v); }
#ifdef OM_ORDERED_SSE2
    friend Mask operator>(Pack a, Pack b) { return {_mm_cmpgt_pd(a.v,b.v)}; }
    friend Mask operator>=(Pack a, Pack b) { return {_mm_cmpge_pd(a.v,b.v)}; }
    friend Pack choose(Mask m, Pack a, Pack b) {
        return _mm_or_pd(_mm_and_pd(m.bits,a.v),_mm_andnot_pd(m.bits,b.v));
    }
#else
    friend Mask operator>(Pack a, Pack b) { return {_mm256_cmp_pd(a.v,b.v,_CMP_GT_OQ)}; }
    friend Mask operator>=(Pack a, Pack b) { return {_mm256_cmp_pd(a.v,b.v,_CMP_GE_OQ)}; }
    friend Pack choose(Mask m, Pack a, Pack b) { return _mm256_blendv_pd(b.v,a.v,m.bits); }
#endif
#endif
#undef OM_PD
#endif
    friend Mask operator<(Pack a, Pack b) { return b>a; }
    friend Mask operator<=(Pack a, Pack b) { return b>=a; }
};

// Supply harmless denominators for inactive lanes before evaluating the
// quotient. In particular, a plane has zero quadratic coefficient.
OM_RAY_INLINE Pack root_ratio(Pack numerator, Pack denominator) {
    const auto valid = abs(denominator)>0.;
    return choose(valid,numerator/choose(valid,denominator,1.),physics::Infinity);
}
#if defined(OM_ORDERED_WIDTH)
} // namespace
#endif
} // namespace om::ordered::simd
#endif
