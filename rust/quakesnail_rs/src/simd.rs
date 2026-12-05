//! Isolated Quad-SIMD leaf helpers for `quakesnail_rs`.
//!
//! All `unsafe` SIMD intrinsics are strictly confined to this module and gated on
//! compile-time `target_feature` flags (`avx2` + `fma`, `sse2`, `neon`, `simd128`)
//! with portable scalar fallbacks.

/// Portable scalar IEEE-754 `f32` square root with subnormal scaling.
#[inline(always)]
pub fn fast_sqrt_scalar_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    // Scale subnormal inputs into normal IEEE-754 range before bit-halving
    let (x_norm, scale) = if x < f32::from_bits(0x0080_0000) {
        (x * 16777216.0f32, 1.0f32 / 4096.0f32)
    } else {
        (x, 1.0f32)
    };
    let mut guess = f32::from_bits((x_norm.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..4 {
        guess = 0.5f32 * (guess + x_norm / guess);
    }
    guess * scale
}

/// Portable scalar IEEE-754 `f64` square root with subnormal scaling.
#[inline(always)]
pub fn fast_sqrt_scalar_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f64::from_bits(0x0010_0000_0000_0000) {
        (x * 18014398509481984.0f64, 1.0f64 / 134217728.0f64)
    } else {
        (x, 1.0f64)
    };
    let mut guess = f64::from_bits((x_norm.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..5 {
        guess = 0.5f64 * (guess + x_norm / guess);
    }
    guess * scale
}

/// Hardware-accelerated `f32` square root with portable scalar fallback.
#[inline(always)]
pub fn fast_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        // SAFETY: `target_feature = "sse2"` is verified at compile time; SSE2 scalar sqrt has no memory access.
        unsafe {
            use core::arch::x86_64::*;
            _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `target_feature = "neon"` is verified at compile time; NEON register sqrt has no memory access.
        unsafe {
            use core::arch::aarch64::*;
            vgetq_lane_f32::<0>(vsqrtq_f32(vdupq_n_f32(x)))
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        fast_sqrt_scalar_f32(x)
    }
}

/// Hardware-accelerated `f64` square root with portable scalar fallback.
#[inline(always)]
pub fn fast_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        // SAFETY: `target_feature = "sse2"` is verified at compile time; SSE2 scalar sqrt has no memory access.
        unsafe {
            use core::arch::x86_64::*;
            _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `target_feature = "neon"` is verified at compile time; NEON register sqrt has no memory access.
        unsafe {
            use core::arch::aarch64::*;
            vgetq_lane_f64::<0>(vsqrtq_f64(vdupq_n_f64(x)))
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(x)))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        fast_sqrt_scalar_f64(x)
    }
}

/// Portable scalar dot product over equal-length prefixes of `f32` slices.
#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    let mut i = 0usize;
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Quad-SIMD dot product over equal-length `f32` slices.
///
/// Dispatches to:
/// - `x86_64` AVX2+FMA (`_mm256_fmadd_ps`) when enabled at compile time
/// - `x86_64` SSE2 (`_mm_mul_ps` / `_mm_add_ps`) when enabled at compile time
/// - `aarch64` NEON (`vfmaq_f32`) when enabled at compile time
/// - `wasm32` `simd128` (`f32x4_mul` / `f32x4_add`) when enabled at compile time
/// - Portable scalar fallback otherwise
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"))]
    {
        // SAFETY: `avx2` + `fma` are verified at compile time; `i + 8 <= n <= a.len().min(b.len())`
        // guarantees every unaligned 8-lane load is strictly within slice bounds.
        unsafe {
            use core::arch::x86_64::*;
            let mut acc = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= n {
                let va = _mm256_loadu_ps(a.as_ptr().add(i));
                let vb = _mm256_loadu_ps(b.as_ptr().add(i));
                acc = _mm256_fmadd_ps(va, vb, acc);
                i += 8;
            }
            let mut tmp = [0.0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            let mut sum =
                (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
            while i < n {
                sum += a[i] * b[i];
                i += 1;
            }
            sum
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "sse2",
        not(all(target_feature = "avx2", target_feature = "fma"))
    ))]
    {
        // SAFETY: `sse2` is verified at compile time; `i + 4 <= n <= a.len().min(b.len())`
        // guarantees every unaligned 4-lane load is strictly within slice bounds.
        unsafe {
            use core::arch::x86_64::*;
            let mut acc = _mm_setzero_ps();
            let mut i = 0usize;
            while i + 4 <= n {
                let va = _mm_loadu_ps(a.as_ptr().add(i));
                let vb = _mm_loadu_ps(b.as_ptr().add(i));
                acc = _mm_add_ps(acc, _mm_mul_ps(va, vb));
                i += 4;
            }
            let mut tmp = [0.0f32; 4];
            _mm_storeu_ps(tmp.as_mut_ptr(), acc);
            let mut sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
            while i < n {
                sum += a[i] * b[i];
                i += 1;
            }
            sum
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `neon` is verified at compile time; `i + 4 <= n <= a.len().min(b.len())`
        // guarantees every 4-lane load is strictly within slice bounds.
        unsafe {
            use core::arch::aarch64::*;
            let mut acc = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i + 4 <= n {
                let va = vld1q_f32(a.as_ptr().add(i));
                let vb = vld1q_f32(b.as_ptr().add(i));
                acc = vfmaq_f32(acc, va, vb);
                i += 4;
            }
            let mut sum = vaddvq_f32(acc);
            while i < n {
                sum += a[i] * b[i];
                i += 1;
            }
            sum
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: `simd128` is verified at compile time; `i + 4 <= n <= a.len().min(b.len())`
        // guarantees every 4-lane load is strictly within slice bounds.
        unsafe {
            use core::arch::wasm32::*;
            let mut acc = f32x4_splat(0.0);
            let mut i = 0usize;
            while i + 4 <= n {
                let va = v128_load(a.as_ptr().add(i) as *const v128);
                let vb = v128_load(b.as_ptr().add(i) as *const v128);
                acc = f32x4_add(acc, f32x4_mul(va, vb));
                i += 4;
            }
            let mut sum = f32x4_extract_lane::<0>(acc)
                + f32x4_extract_lane::<1>(acc)
                + f32x4_extract_lane::<2>(acc)
                + f32x4_extract_lane::<3>(acc);
            while i < n {
                sum += a[i] * b[i];
                i += 1;
            }
            sum
        }
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2", target_feature = "fma"),
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        dot_f32_scalar(a, b)
    }
}
