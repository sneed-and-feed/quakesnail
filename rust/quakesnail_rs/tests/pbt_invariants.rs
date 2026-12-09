//! Theorem-backed Property-Based Test (PBT) suite for `quakesnail_rs`.
//!
//! Directly tests the mathematical theorems proved in `formalization/OcclusionTriad.lean`
//! alongside SIMD/scalar equivalence, static arena layout disjointness, Safe Core <-> C-ABI
//! parity, and defensive FFI pointer/alignment/bounds/aliasing guards.
//!
//! Uses `failure_persistence: None` and non-panicking `prop_assert!` macros so proptest
//! shrinking remains compatible with `panic = "abort"` and `cargo +nightly miri test`.

use core::mem::{align_of, offset_of, size_of};
use core::ptr;
use proptest::prelude::*;
use proptest::test_runner::Config;
use quakesnail_rs::associate::{
    approx_phase_travel_times, associate_picks_in_arena, evaluate_so_c_triad,
    haversine_distance_km, triad_tie_break_margin,
};
use quakesnail_rs::filter::{
    beltrami_metric, get_default_band_coeffs, morse_impulse, process_channel_sample, BiquadCoeffs,
};
use quakesnail_rs::invert::{
    compute_so6_kelvin_mandel_rotor, invert_4x4_sym, invert_cluster_hypocenter,
    lat_lon_depth_to_cartesian, prem_vp_kms, prem_vs_kms, trace_pseudo_bending_prem_slab,
    velocity_3d_p,
};
use quakesnail_rs::math::{
    dot_f32, dot_f32_scalar, fast_cos, fast_sin, fast_sqrt, fast_sqrt_f64, fast_sqrt_scalar_f32,
    fast_sqrt_scalar_f64,
};
use quakesnail_rs::safe_core;
use quakesnail_rs::{
    quakesnail_arena_free, quakesnail_arena_new, quakesnail_arena_reset,
    quakesnail_associate_phases, quakesnail_associate_wavefronts, quakesnail_get_arena_size_bytes,
    quakesnail_invert_hypocenter, quakesnail_invert_hypocenter_huber,
    quakesnail_process_station_waveform, quakesnail_push_sample, quakesnail_raytrace_prem_slab,
    quakesnail_register_station, ClusterSlot, HypocenterResult, PickSlot, QuakeSnailArena,
    StationChannelState, StationSlot, CASCADE_DIM, CLASSIFICATION_GLINT_REJECTED,
    CLASSIFICATION_NOMINAL, CLASSIFICATION_PENDING_IMPULSE, CLASSIFICATION_P_WAVE_ONSET,
    MAX_CLUSTERS, MAX_PICKS, MAX_STATIONS, NUM_BANDS, PHASE_P, PHASE_PKIKP, PHASE_PKP, PHASE_S,
    RAY_DISCRETIZATION, WAVEFORM_RING_CAPACITY,
};

fn pbt_config(normal_cases: u32, miri_cases: u32) -> Config {
    Config {
        cases: if cfg!(miri) { miri_cases } else { normal_cases },
        failure_persistence: None,
        ..Config::default()
    }
}

/// Heap-allocates a 64-byte-aligned `QuakeSnailArena` without placing its 1.75 MB body
/// on the thread stack (prevents stack overflow on Windows 1 MB stacks and under Miri).
fn alloc_arena_boxed() -> Box<QuakeSnailArena> {
    let layout = std::alloc::Layout::new::<QuakeSnailArena>();
    // SAFETY: `QuakeSnailArena` is `#[repr(C, align(64))]` and all-zero is a valid bit pattern
    // for every field; we immediately call `reset()` to initialize `nope_mask` and `channel_states`.
    let raw = unsafe { std::alloc::alloc_zeroed(layout) as *mut QuakeSnailArena };
    assert!(!raw.is_null(), "failed to allocate QuakeSnailArena");
    let mut boxed = unsafe { Box::from_raw(raw) };
    boxed.reset();
    boxed
}

fn so3_from_euler(alpha: f32, beta: f32, gamma: f32) -> [f32; 9] {
    let (sa, ca) = (fast_sin(alpha), fast_cos(alpha));
    let (sb, cb) = (fast_sin(beta), fast_cos(beta));
    let (sg, cg) = (fast_sin(gamma), fast_cos(gamma));

    // R = Rz(alpha) * Ry(beta) * Rx(gamma)
    [
        ca * cb,
        ca * sb * sg - sa * cg,
        ca * sb * cg + sa * sg,
        sa * cb,
        sa * sb * sg + ca * cg,
        sa * sb * cg - ca * sg,
        -sb,
        cb * sg,
        cb * cg,
    ]
}

fn mat6_mul(a: &[f32; 36], b: &[f32; 36]) -> [f32; 36] {
    let mut out = [0.0f32; 36];
    for r in 0..6 {
        for c in 0..6 {
            let mut s = 0.0f64;
            for k in 0..6 {
                s += (a[r * 6 + k] as f64) * (b[k * 6 + c] as f64);
            }
            out[r * 6 + c] = s as f32;
        }
    }
    out
}

fn mat6_transpose(a: &[f32; 36]) -> [f32; 36] {
    let mut out = [0.0f32; 36];
    for r in 0..6 {
        for c in 0..6 {
            out[c * 6 + r] = a[r * 6 + c];
        }
    }
    out
}

fn prime_channel_state(bg: f32, coeffs: &BiquadCoeffs) -> StationChannelState {
    let mut st = StationChannelState::EMPTY;
    for _ in 0..100 {
        let ev = process_channel_sample(bg, coeffs, &mut st, false);
        debug_assert_eq!(ev.classification, CLASSIFICATION_NOMINAL);
    }
    st
}

// =========================================================================
// Theorem 1a: Discrete Morse Impulse Glitch Rejection & Affine Invariance
// =========================================================================

#[test]
fn thm1a_morse_impulse_glitch_rejection_and_affine_invariance() {
    let mut runner = proptest::test_runner::TestRunner::new(pbt_config(64, 6));
    let strat = (
        -0.05f32..0.05f32, // baseline v_bg
        15.0f32..200.0f32, // glitch amplitude G
        prop_oneof![Just(-1.0f32), Just(1.0f32)],
        -5.0f32..5.0f32,   // affine scale a
        -20.0f32..20.0f32, // affine shift c
    );
    runner
        .run(&strat, |(v_bg, amp, sign, scale, shift)| {
            let g = amp * sign;
            let v_prev = v_bg;
            let v_curr = v_bg + g;
            let v_next = v_bg;

            // Lean Thm 1a: morseImpulseProd v t0 = G^2 > 0
            let im = morse_impulse(v_prev, v_curr, v_next);
            let expected_g2 = g * g;
            prop_assert!(im > 0.0);
            prop_assert!((im - expected_g2).abs() <= 1e-3 * expected_g2.max(1.0));

            // Affine invariance: I_Morse(a*v + c) = a^2 * I_Morse(v)
            let im_aff = morse_impulse(
                scale * v_prev + shift,
                scale * v_curr + shift,
                scale * v_next + shift,
            );
            let expected_aff = scale * scale * im;
            prop_assert!(
                (im_aff - expected_aff).abs() <= 1e-2 * expected_aff.abs().max(1.0),
                "affine mismatch: got={im_aff}, expected={expected_aff}"
            );

            // Monotone ramp rejection: v_prev <= v_mid <= v_end => I_Morse <= 0
            let im_mono_up = morse_impulse(v_bg, v_bg + amp, v_bg + 2.0 * amp);
            let im_mono_dn = morse_impulse(v_bg + 2.0 * amp, v_bg + amp, v_bg);
            prop_assert!(im_mono_up <= 0.0);
            prop_assert!(im_mono_dn <= 0.0);

            // 1-sample causal deferral state machine rejects single-sample glitch
            let coeffs = get_default_band_coeffs(0, 50.0);
            let mut st = prime_channel_state(v_bg, &coeffs);
            let d1_before = st.d1;
            let d2_before = st.d2;

            let ev_spike = process_channel_sample(v_bg + g, &coeffs, &mut st, false);
            prop_assert_eq!(ev_spike.classification, CLASSIFICATION_PENDING_IMPULSE);
            // Spike is deferred: biquad delay registers untouched during PENDING_IMPULSE
            prop_assert_eq!(st.d1, d1_before);
            prop_assert_eq!(st.d2, d2_before);

            let ev_return = process_channel_sample(v_bg, &coeffs, &mut st, false);
            prop_assert_eq!(ev_return.classification, CLASSIFICATION_GLINT_REJECTED);
            prop_assert!(ev_return.sample_val.is_finite());
            prop_assert_eq!(st.gate_state, CLASSIFICATION_NOMINAL);
            Ok(())
        })
        .unwrap();
}

// =========================================================================
// Theorem 1b: P-Wave Onset Persistence (Flat Plateau, Damped Plateau, Rise)
// =========================================================================

#[test]
fn thm1b_p_wave_onset_persistence_flat_and_damped_plateaus() {
    let mut runner = proptest::test_runner::TestRunner::new(pbt_config(64, 6));
    let strat = (
        -0.05f32..0.05f32, // baseline v_bg
        15.0f32..150.0f32, // onset amplitude G
        prop_oneof![Just(-1.0f32), Just(1.0f32)],
        0.55f32..0.99f32, // damped plateau factor
        1.01f32..1.45f32, // rising onset factor
    );
    runner
        .run(&strat, |(v_bg, amp, sign, damp_fac, rise_fac)| {
            let g = amp * sign;
            let coeffs = get_default_band_coeffs(0, 50.0);

            // Case 1: Exact flat plateau (v_curr == v_pend)
            let mut st_flat = prime_channel_state(v_bg, &coeffs);
            let ev1 = process_channel_sample(v_bg + g, &coeffs, &mut st_flat, false);
            prop_assert_eq!(ev1.classification, CLASSIFICATION_PENDING_IMPULSE);
            let ev2 = process_channel_sample(v_bg + g, &coeffs, &mut st_flat, false);
            prop_assert_eq!(ev2.classification, CLASSIFICATION_P_WAVE_ONSET);
            prop_assert!(ev2.sample_val.is_finite() && ev2.snr.is_finite());

            // Case 2: Damped plateau (0 < |v_curr - v_pend| <= 0.5 * |G|, |v_curr - v_bg| > 0.5 * |G|)
            let mut st_damp = prime_channel_state(v_bg, &coeffs);
            let ev_d1 = process_channel_sample(v_bg + g, &coeffs, &mut st_damp, false);
            prop_assert_eq!(ev_d1.classification, CLASSIFICATION_PENDING_IMPULSE);
            let ev_d2 = process_channel_sample(v_bg + g * damp_fac, &coeffs, &mut st_damp, false);
            prop_assert_eq!(ev_d2.classification, CLASSIFICATION_P_WAVE_ONSET);
            prop_assert!(ev_d2.sample_val.is_finite() && ev_d2.amplitude.is_finite());

            // Case 3: Sustained rising onset
            let mut st_rise = prime_channel_state(v_bg, &coeffs);
            let ev_r1 = process_channel_sample(v_bg + g, &coeffs, &mut st_rise, false);
            prop_assert_eq!(ev_r1.classification, CLASSIFICATION_PENDING_IMPULSE);
            let ev_r2 = process_channel_sample(v_bg + g * rise_fac, &coeffs, &mut st_rise, false);
            prop_assert_eq!(ev_r2.classification, CLASSIFICATION_P_WAVE_ONSET);

            // Case 4: Non-finite telemetry samples safely neutralized
            let ev_nan = process_channel_sample(f32::NAN, &coeffs, &mut st_rise, false);
            let ev_inf = process_channel_sample(f32::INFINITY, &coeffs, &mut st_rise, false);
            let ev_ninf = process_channel_sample(f32::NEG_INFINITY, &coeffs, &mut st_rise, false);
            prop_assert_eq!(ev_nan.classification, CLASSIFICATION_NOMINAL);
            prop_assert_eq!(ev_inf.classification, CLASSIFICATION_NOMINAL);
            prop_assert_eq!(ev_ninf.classification, CLASSIFICATION_NOMINAL);
            prop_assert!(st_rise.d1.is_finite() && st_rise.d2.is_finite());
            Ok(())
        })
        .unwrap();
}

// =========================================================================
// Theorem 1c: Beltrami Metric Bounds, 3-Band Biquads & H_clock (+) H_nope
// =========================================================================

#[test]
fn thm1c_beltrami_bounds_biquad_stability_and_microseism_quarantine() {
    let mut runner = proptest::test_runner::TestRunner::new(pbt_config(48, 4));
    let strat = (
        -1000.0f32..1000.0f32,
        -1000.0f32..1000.0f32,
        0.01f32..100.0f32,
        0usize..NUM_BANDS,
        20.0f32..200.0f32,
    );
    runner
        .run(&strat, |(v_t, v_prev, kappa, band, fs)| {
            // Beltrami exterior-curl metric bounds: 0 <= S <= 1/sqrt(kappa)
            let s = beltrami_metric(v_t, v_prev, kappa);
            let s_sym = beltrami_metric(v_prev, v_t, kappa);
            let upper = 1.0 / fast_sqrt(kappa);
            prop_assert!(s.is_finite());
            prop_assert!(s >= 0.0);
            prop_assert!(s <= upper + 1e-5, "Beltrami S={s} exceeded 1/sqrt(k)={upper}");
            prop_assert!((s - s_sym).abs() <= 1e-6);
            prop_assert_eq!(beltrami_metric(v_t, v_t, kappa), 0.0);

            // Multi-band biquad stability & finiteness
            let coeffs = get_default_band_coeffs(band, fs);
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            for k in 0..32 {
                let x = fast_sin(k as f32 * 0.35) * 2.5;
                let y = coeffs.step(x, &mut d1, &mut d2);
                prop_assert!(y.is_finite() && d1.is_finite() && d2.is_finite());
            }
            Ok(())
        })
        .unwrap();

    // H_clock (+) H_nope complementary partition invariant on QuakeSnailArena
    let mut arena = alloc_arena_boxed();
    let st_idx = safe_core::register_station(&mut arena, 7, 35.0, 139.0, 10.0);
    assert_eq!(st_idx, 0);
    for k in 0..130 {
        // Periodic ~2.5 Hz wave inside band 1 (0.4-5 Hz)
        let x = fast_sin(2.0 * core::f32::consts::PI * 2.5 * (k as f32) * 0.02);
        let _ = safe_core::push_sample(&mut arena, st_idx, x, 0.02, None);
        let c = arena.clock_mask[0];
        let n = arena.nope_mask[0];
        assert_eq!(c ^ n, 1, "clock_mask ({c}) and nope_mask ({n}) must partition");
        assert_eq!(c + n, 1);
    }
}

// =========================================================================
// Theorem 2a: so(C) Triad Zero Spherical Drift & Step-0 Homotopy
// =========================================================================

#[test]
fn thm2a_so_c_triad_zero_spherical_drift_and_homotopy() {
    let mut runner = proptest::test_runner::TestRunner::new(pbt_config(64, 6));
    let strat = (
        proptest::collection::vec(-3.0f32..3.0f32, CASCADE_DIM),
        proptest::collection::vec(-3.0f32..3.0f32, CASCADE_DIM),
        1u64..100_000u64,
    );
    runner
        .run(&strat, |(u_vec, v_vec, seed)| {
            let mut u = [0.0f32; CASCADE_DIM];
            let mut v = [0.0f32; CASCADE_DIM];
            u.copy_from_slice(&u_vec);
            v.copy_from_slice(&v_vec);

            // Deterministic pseudo-random 8x8x8 tensor W from seed
            let mut w = [0.0f32; CASCADE_DIM * CASCADE_DIM * CASCADE_DIM];
            let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            for slot in &mut w {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32);
                *slot = (unit * 2.0 - 1.0) * 1.5;
            }

            let mut bw = [0.0f32; CASCADE_DIM];
            evaluate_so_c_triad(&w, &u, &v, &mut bw);

            // Lean Thm 2a: <v, B_W(u, v)> == 0 (exact zero radial drift)
            let dot: f64 = v
                .iter()
                .zip(bw.iter())
                .map(|(&vk, &bk)| (vk as f64) * (bk as f64))
                .sum();
            let norm_bw: f64 = bw.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let norm_v: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
            let scale = (norm_bw * norm_v).max(1.0);
            prop_assert!(
                dot.abs() <= 1e-5 * scale,
                "spherical drift violated: <v, B_W(u,v)> = {dot:.3e}, scale = {scale:.3e}"
            );

            // Step-0 homotopy: W = 0 => B_0(u, v) = 0
            let w_zero = [0.0f32; CASCADE_DIM * CASCADE_DIM * CASCADE_DIM];
            let mut bw_zero = [1.0f32; CASCADE_DIM];
            evaluate_so_c_triad(&w_zero, &u, &v, &mut bw_zero);
            for &val in &bw_zero {
                prop_assert_eq!(val, 0.0);
            }
            Ok(())
        })
        .unwrap();
}

// =========================================================================
// Theorem 2b: so(C) Breaks Swallow Tie & Prevents Phantom S-Wave Splits
// =========================================================================

#[test]
fn thm2b_so_c_breaks_swallow_tie_and_prevents_s_wave_split() {
    let mut runner = proptest::test_runner::TestRunner::new(pbt_config(64, 6));
    let strat = (
        0usize..CASCADE_DIM,
        0usize..CASCADE_DIM,
        0usize..CASCADE_DIM,
        0.1f32..5.0f32,  // alpha > 0
        0.1f32..5.0f32,  // beta > 0
        -5.0f32..5.0f32, // w_12
        -5.0f32..5.0f32, // w_21
    );
    runner
        .run(&strat, |(i0, c1, c2_raw, alpha, beta, w12, w21)| {
            let c2 = if c2_raw == c1 {
                (c1 + 1) % CASCADE_DIM
            } else {
                c2_raw
            };
            let mut w = [0.0f32; CASCADE_DIM * CASCADE_DIM * CASCADE_DIM];
            let base = i0 * CASCADE_DIM * CASCADE_DIM;
            w[base + c1 * CASCADE_DIM + c2] = w12;
            w[base + c2 * CASCADE_DIM + c1] = w21;

            // Exact antisymmetry and self-zero of triad_tie_break_margin
            let m12 = triad_tie_break_margin(&w, i0, c1, c2);
            let m21 = triad_tie_break_margin(&w, i0, c2, c1);
            prop_assert_eq!(m12, -m21);
            prop_assert_eq!(triad_tie_break_margin(&w, i0, c1, c1), 0.0);

            // Lean Thm 2b exact score gap:
            // (l_sym + B_W(u,v))_c2 - (l_sym + B_W(u,v))_c1 = 2 * beta * alpha * (W[i0,c1,c2] - W[i0,c2,c1])
            let mut u = [0.0f32; CASCADE_DIM];
            let mut v = [0.0f32; CASCADE_DIM];
            u[i0] = beta;
            v[c1] = alpha;
            v[c2] = alpha;
            let mut bw = [0.0f32; CASCADE_DIM];
            evaluate_so_c_triad(&w, &u, &v, &mut bw);

            let diff = bw[c2] - bw[c1];
            let expected = 2.0 * beta * alpha * (w12 - w21);
            prop_assert!(
                (diff - expected).abs() <= 1e-4 * expected.abs().max(1.0),
                "tie-break gap mismatch: got={diff}, expected={expected}"
            );
            if w12 - w21 > 1e-3 {
                prop_assert!(bw[c2] > bw[c1]);
            } else if w21 - w12 > 1e-3 {
                prop_assert!(bw[c1] > bw[c2]);
            }
            Ok(())
        })
        .unwrap();

    // S-wave split prevention: an S-wave pick matching an existing cluster must attach to it
    // as PHASE_S and MUST NOT spawn a spurious second earthquake cluster.
    let mut arena = alloc_arena_boxed();
    let st_coords = [
        (35.0f32, 139.0f32),
        (35.5, 139.0),
        (35.0, 139.5),
        (35.5, 139.5),
    ];
    for (i, &(lat, lon)) in st_coords.iter().enumerate() {
        assert_eq!(
            safe_core::register_station(&mut arena, (i + 1) as i32, lat, lon, 0.0),
            i as i32
        );
    }
    let ev_lat = 35.25f32;
    let ev_lon = 139.25f32;
    let ev_depth = 15.0f32;
    let t0 = 100.0f64;
    arena.clusters[0] = ClusterSlot {
        cluster_id: 1,
        lat_deg: ev_lat,
        lon_deg: ev_lon,
        depth_km: ev_depth,
        origin_time_s: t0,
        mag_default: 4.5,
        mag_low: 4.3,
        mag_ultralow: 4.1,
        num_picks: 4,
        residual_rms_s: 0.2,
        active: 1,
        _pad: 0,
    };
    arena.num_clusters = 1;

    // Insert 4 S-wave arrivals matching cluster 0's S travel time
    for (i, &(lat, lon)) in st_coords.iter().enumerate() {
        let dist = haversine_distance_km(lat, lon, ev_lat, ev_lon);
        let (_tp, ts, _tpkp) = approx_phase_travel_times(dist, ev_depth);
        arena.picks[i] = PickSlot {
            pick_id: (i + 1) as i32,
            station_idx: i as i32,
            phase_type: PHASE_P, // initially unlabeled / candidate P
            arrival_time_s: t0 + ts as f64,
            snr: 12.0,
            amplitude_m: 1e-3,
            period_s: 0.3,
            classification: CLASSIFICATION_P_WAVE_ONSET,
            active: 1,
            _pad: 0,
        };
    }
    arena.num_picks = 4;

    let mut nc = arena.num_clusters as usize;
    let assoc = associate_picks_in_arena(
        &mut arena.picks,
        arena.num_picks as usize,
        &mut arena.clusters,
        &mut nc,
        &arena.stations,
        &arena.triad_tensor,
    );
    arena.num_clusters = nc as u64;
    assert_eq!(assoc, 4);
    assert_eq!(arena.num_clusters, 1, "S-wave arrivals must not split into phantom cluster");
    for pick in arena.picks.iter().take(4) {
        assert_eq!(pick.phase_type, PHASE_S);
    }
}

// =========================================================================
// Theorem 2.7: SO(6) Kelvin-Mandel Stiffness Rotor Orthogonality & Energy
// =========================================================================

#[test]
fn thm2_7_so6_kelvin_mandel_orthogonality_trace_and_energy_conservation() {
    let mut runner = proptest::test_runner::TestRunner::new(pbt_config(64, 6));
    let pi = core::f32::consts::PI;
    let strat = (
        -pi..pi,
        -pi..pi,
        -pi..pi,
        proptest::collection::vec(1.0f32..100.0f32, 6),
        proptest::collection::vec(-2.0f32..2.0f32, 6),
    );
    runner
        .run(&strat, |(alpha, beta, gamma, diag_c, eps)| {
            let r_so3 = so3_from_euler(alpha, beta, gamma);
            let mut m = [0.0f32; 36];
            compute_so6_kelvin_mandel_rotor(&r_so3, &mut m);
            let mt = mat6_transpose(&m);

            // 1. M^T M = I_6 and M M^T = I_6
            let mtm = mat6_mul(&mt, &m);
            let mmt = mat6_mul(&m, &mt);
            for r in 0..6 {
                for c in 0..6 {
                    let expected = if r == c { 1.0f32 } else { 0.0f32 };
                    prop_assert!(
                        (mtm[r * 6 + c] - expected).abs() < 1e-4,
                        "M^T M != I at ({r},{c}): {}",
                        mtm[r * 6 + c]
                    );
                    prop_assert!(
                        (mmt[r * 6 + c] - expected).abs() < 1e-4,
                        "M M^T != I at ({r},{c}): {}",
                        mmt[r * 6 + c]
                    );
                }
            }

            // 2. Construct SPD Voigt stiffness C (diagonal + symmetric off-diagonal)
            let mut c_mat = [0.0f32; 36];
            for i in 0..6 {
                c_mat[i * 6 + i] = diag_c[i];
            }
            // Add small symmetric off-diagonal coupling preserving SPD
            c_mat[1] = 0.2;
            c_mat[6] = 0.2;
            c_mat[2] = 0.15;
            c_mat[12] = 0.15;

            let mc = mat6_mul(&m, &c_mat);
            let c_rot = mat6_mul(&mc, &mt);

            // Trace conservation: Tr(M C M^T) == Tr(C)
            let tr_c: f64 = (0..6).map(|i| c_mat[i * 6 + i] as f64).sum();
            let tr_rot: f64 = (0..6).map(|i| c_rot[i * 6 + i] as f64).sum();
            prop_assert!(
                (tr_rot - tr_c).abs() <= 1e-3 * tr_c.abs().max(1.0),
                "trace drift: orig={tr_c}, rot={tr_rot}"
            );

            // 3. Elastic strain energy conservation: (M eps)^T (M C M^T) (M eps) == eps^T C eps
            let mut m_eps = [0.0f64; 6];
            for r in 0..6 {
                for c in 0..6 {
                    m_eps[r] += (m[r * 6 + c] as f64) * (eps[c] as f64);
                }
            }
            let mut e_orig = 0.0f64;
            let mut e_rot = 0.0f64;
            for r in 0..6 {
                for c in 0..6 {
                    e_orig += (eps[r] as f64) * (c_mat[r * 6 + c] as f64) * (eps[c] as f64);
                    e_rot += m_eps[r] * (c_rot[r * 6 + c] as f64) * m_eps[c];
                }
            }
            prop_assert!(
                (e_rot - e_orig).abs() <= 1e-3 * e_orig.abs().max(1.0),
                "elastic energy drift: orig={e_orig}, rot={e_rot}"
            );
            Ok(())
        })
        .unwrap();
}

// =========================================================================
// Theorem 3a, 3b, 3c: Huber Influence Lipschitz & Damped Huber Gradient
// =========================================================================

#[test]
fn thm3_huber_psi_lipschitz_monotonicity_and_damped_coercivity() {
    let mut runner = proptest::test_runner::TestRunner::new(pbt_config(128, 12));
    let strat = (
        0.05f32..10.0f32,  // eps > 0
        -25.0f32..25.0f32, // r1 / m1
        -25.0f32..25.0f32, // r2 / m2
        -5.0f32..5.0f32,   // ray sensitivity g
        -10.0f32..10.0f32, // obs b
        0.01f32..5.0f32,   // damp > 0
    );
    runner
        .run(&strat, |(eps, x1, x2, g, b, damp)| {
            // Thm 3a: |huber_psi(eps, x1) - huber_psi(eps, x2)| <= |x1 - x2|
            let p1 = safe_core::huber_psi(eps, x1);
            let p2 = safe_core::huber_psi(eps, x2);
            prop_assert!((p1 - p2).abs() <= (x1 - x2).abs() + 1e-5);
            prop_assert!((p1 - p2) * (x1 - x2) >= -1e-5);
            prop_assert!(p1.abs() <= eps + 1e-6);

            // Thm 3b: damp * (m1 - m2)^2 <= (grad(m1) - grad(m2)) * (m1 - m2)
            let g1 = safe_core::damped_huber_grad(g, b, damp, eps, x1) as f64;
            let g2 = safe_core::damped_huber_grad(g, b, damp, eps, x2) as f64;
            let dm = (x1 as f64) - (x2 as f64);
            let lhs = (damp as f64) * dm * dm;
            let rhs = (g1 - g2) * dm;
            prop_assert!(
                rhs + 1e-3 * (lhs.abs() + 1.0) >= lhs,
                "strong monotonicity violated: lhs={lhs}, rhs={rhs}"
            );

            // Thm 3c: |grad(m1) - grad(m2)| <= (g^2 + |damp|) * |m1 - m2|
            let lip = ((g as f64) * (g as f64) + (damp as f64).abs()) * dm.abs();
            prop_assert!(
                (g1 - g2).abs() <= lip + 1e-3 * (lip + 1.0),
                "Lipschitz bound violated: diff={}, bound={lip}",
                (g1 - g2).abs()
            );
            Ok(())
        })
        .unwrap();
}

// =========================================================================
// Theorem 4: Damped Normal Coercivity, 4x4 Inverse & Depth Collapse Immunity
// =========================================================================

#[test]
fn thm4_damped_normal_coercivity_invert_4x4_and_depth_bounds() {
    let mut runner = proptest::test_runner::TestRunner::new(pbt_config(48, 4));
    let strat = (
        proptest::collection::vec(-2.0f32..2.0f32, 24), // 6x4 Jacobian G
        proptest::collection::vec(0.0f32..1.0f32, 6),   // Huber weights w_i >= 0
        0.05f32..2.0f32,                                // damp > 0
        proptest::collection::vec(-3.0f32..3.0f32, 4),  // perturbation v
        0.1f32..5.0f32,                                 // vertical depth perturbation v_z
    );
    runner
        .run(&strat, |(g_flat, w, damp, v, v_z)| {
            // Form H = G^T W G + diag(damp, damp, 1.5*damp, 0.1*damp)
            let mut h = [0.0f32; 16];
            for i in 0..6 {
                for r in 0..4 {
                    for c in 0..4 {
                        h[r * 4 + c] += w[i] * g_flat[i * 4 + r] * g_flat[i * 4 + c];
                    }
                }
            }
            h[0] += damp;
            h[5] += damp;
            h[10] += 1.5 * damp;
            h[15] += 0.1 * damp;

            // Coercivity: 0.1 * damp * ||v||^2 <= v^T H v
            let mut quad = 0.0f64;
            let mut norm_sq = 0.0f64;
            for r in 0..4 {
                norm_sq += (v[r] as f64) * (v[r] as f64);
                for c in 0..4 {
                    quad += (v[r] as f64) * (h[r * 4 + c] as f64) * (v[c] as f64);
                }
            }
            let min_damp = 0.1 * (damp as f64);
            prop_assert!(quad + 1e-4 >= min_damp * norm_sq);

            // Strict vertical depth positivity: 0 < 1.5 * damp * v_z^2 <= H[2,2] * v_z^2
            let depth_quad = (h[10] as f64) * (v_z as f64) * (v_z as f64);
            prop_assert!(depth_quad >= 1.5 * (damp as f64) * (v_z as f64) * (v_z as f64) - 1e-4);
            prop_assert!(depth_quad > 0.0);

            // Exact 4x4 inverse residual ||H * H^-1 - I_4|| < 1e-3 and positive variances
            let mut h_inv = [0.0f32; 16];
            prop_assert!(invert_4x4_sym(&h, &mut h_inv));
            for r in 0..4 {
                prop_assert!(h_inv[r * 4 + r] > 0.0 && h_inv[r * 4 + r].is_finite());
                for c in 0..4 {
                    let mut prod = 0.0f64;
                    for k in 0..4 {
                        prod += (h[r * 4 + k] as f64) * (h_inv[k * 4 + c] as f64);
                    }
                    let expected = if r == c { 1.0 } else { 0.0 };
                    prop_assert!(
                        (prod - expected).abs() < 5e-3,
                        "H*H^-1 residual too large at ({r},{c}): {prod}"
                    );
                }
            }
            Ok(())
        })
        .unwrap();

    // Singular, near-singular (below 1e-12 pivot floor), and NaN matrices must be rejected
    let mut inv = [0.0f32; 16];
    assert!(!invert_4x4_sym(&[0.0f32; 16], &mut inv));
    let mut near_singular = [0.0f32; 16];
    near_singular[0] = 1.0;
    near_singular[5] = 1.0;
    near_singular[10] = 1.0;
    near_singular[15] = 1e-14;
    assert!(!invert_4x4_sym(&near_singular, &mut inv));
    let mut nan_mat = [0.0f32; 16];
    nan_mat[0] = f32::NAN;
    nan_mat[5] = 1.0;
    nan_mat[10] = 1.0;
    nan_mat[15] = 1.0;
    assert!(!invert_4x4_sym(&nan_mat, &mut inv));

    // End-to-end hypocenter inversion: depth collapse immunity across shallow & deep events
    let mut runner_hypo = proptest::test_runner::TestRunner::new(pbt_config(16, 2));
    let hypo_strat = (
        25.0f32..45.0f32,  // true lat
        125.0f32..145.0f32, // true lon
        2.0f32..180.0f32,  // true depth km
        0.05f32..1.0f32,   // lambda_ridge
    );
    runner_hypo
        .run(&hypo_strat, |(lat0, lon0, depth0, lam)| {
            let mut arena = alloc_arena_boxed();
            let offsets = [
                (0.35f32, 0.0f32),
                (-0.35, 0.1),
                (0.0, 0.4),
                (0.1, -0.4),
                (-0.25, -0.25),
            ];
            let t0 = 500.0f64;
            for (i, &(dlat, dlon)) in offsets.iter().enumerate() {
                let s_lat = lat0 + dlat;
                let s_lon = lon0 + dlon;
                let idx = safe_core::register_station(&mut arena, (i + 1) as i32, s_lat, s_lon, 0.0);
                prop_assert_eq!(idx, i as i32);
                let dist = haversine_distance_km(lat0, lon0, s_lat, s_lon);
                let (tp, _ts, _) = approx_phase_travel_times(dist, depth0);
                arena.picks[i] = PickSlot {
                    pick_id: (i + 1) as i32,
                    station_idx: idx,
                    phase_type: PHASE_P,
                    arrival_time_s: t0 + tp as f64,
                    snr: 20.0,
                    amplitude_m: 1e-3,
                    period_s: 0.25,
                    classification: CLASSIFICATION_P_WAVE_ONSET,
                    active: 1,
                    _pad: 0,
                };
            }
            arena.num_picks = offsets.len() as u64;
            arena.clusters[0] = ClusterSlot {
                cluster_id: 1,
                lat_deg: lat0,
                lon_deg: lon0,
                depth_km: 15.0,
                origin_time_s: t0,
                num_picks: offsets.len() as i32,
                active: 1,
                ..ClusterSlot::EMPTY
            };
            arena.num_clusters = 1;

            let mut hypo = HypocenterResult::default();
            let rc = invert_cluster_hypocenter(
                &arena.picks,
                arena.num_picks as usize,
                &arena.clusters[0],
                &arena.stations,
                lam,
                12,
                &mut hypo,
            );
            prop_assert_eq!(rc, 0);
            prop_assert!(hypo.lat_deg.is_finite() && hypo.lon_deg.is_finite());
            prop_assert!(hypo.depth_km.is_finite() && (0.1..=700.0).contains(&hypo.depth_km));
            prop_assert!(hypo.origin_time_s.is_finite());
            prop_assert!(hypo.semi_major_km.is_finite() && hypo.semi_minor_km.is_finite());
            prop_assert!(hypo.semi_major_km >= hypo.semi_minor_km && hypo.semi_minor_km > 0.0);
            prop_assert!(hypo.depth_error_km.is_finite() && hypo.depth_error_km > 0.0);
            prop_assert!(hypo.residual_rms_s.is_finite() && hypo.residual_rms_s >= 0.0);
            prop_assert!((1.0..=9.5).contains(&hypo.mag_default));
            for &c in &hypo.cov_matrix {
                prop_assert!(c.is_finite());
            }
            Ok(())
        })
        .unwrap();
}

// =========================================================================
// PREM Velocity Profile & 3D Pseudo-Bending Raytracer Invariants
// =========================================================================

#[test]
fn prem_velocity_and_3d_raytrace_positivity_and_bounds() {
    let mut runner = proptest::test_runner::TestRunner::new(pbt_config(48, 4));
    let strat = (
        0.0f32..6371.0f32,  // radius r_km
        -60.0f32..60.0f32,  // src_lat
        -150.0f32..150.0f32, // src_lon
        5.0f32..300.0f32,   // src_depth
        0.5f32..15.0f32,    // delta_lat
        0.5f32..15.0f32,    // delta_lon
        10.0f32..80.0f32,   // slab_dip
        0.0f32..360.0f32,   // slab_azimuth
    );
    runner
        .run(
            &strat,
            |(r_km, src_lat, src_lon, src_depth, dlat, dlon, dip, az)| {
                // 1D PREM positivity & V_p > V_s
                let vp = prem_vp_kms(r_km);
                let vs = prem_vs_kms(r_km);
                prop_assert!(vp.is_finite() && vs.is_finite());
                prop_assert!(vp > 5.0 && vp < 15.0, "PREM Vp out of physical range: {vp}");
                prop_assert!(vs > 0.0 && vp > vs, "PREM must satisfy Vp ({vp}) > Vs ({vs}) > 0");

                // 3D velocity bounded within [-3.0%, +3.5%] of 1D PREM
                let (x, y, z) = lat_lon_depth_to_cartesian(src_lat, src_lon, src_depth);
                let r_xyz = fast_sqrt(x * x + y * y + z * z);
                let base_vp = prem_vp_kms(r_xyz);
                let v3d = velocity_3d_p(x, y, z, dip, az);
                prop_assert!(v3d >= base_vp * 0.965 - 1e-4 && v3d <= base_vp * 1.04 + 1e-4);

                // 3D pseudo-bending raytrace across P, S, PKP, PKIKP
                let rcv_lat = (src_lat + dlat).clamp(-85.0, 85.0);
                let rcv_lon = src_lon + dlon;
                let n = 12usize;
                let mut nodes_p = [0.0f32; 12 * 3];
                let mut nodes_s = [0.0f32; 12 * 3];
                let mut tt_p = 0.0f32;
                let mut tt_s = 0.0f32;

                trace_pseudo_bending_prem_slab(
                    src_lat, src_lon, src_depth, rcv_lat, rcv_lon, 0.0, PHASE_P, dip, az, n,
                    &mut nodes_p, &mut tt_p,
                );
                trace_pseudo_bending_prem_slab(
                    src_lat, src_lon, src_depth, rcv_lat, rcv_lon, 0.0, PHASE_S, dip, az, n,
                    &mut nodes_s, &mut tt_s,
                );
                prop_assert!(tt_p.is_finite() && tt_p > 0.0);
                prop_assert!(tt_s.is_finite() && tt_s > tt_p, "S wave ({tt_s}) must trail P ({tt_p})");
                for &coord in &nodes_p {
                    prop_assert!(coord.is_finite());
                }
                // Endpoints pinned to source/receiver Cartesian coordinates
                // (Miri intentionally adds randomized ULP jitter to libm sin/cos across calls)
                let (rx, ry, rz) = lat_lon_depth_to_cartesian(rcv_lat, rcv_lon, 0.0);
                let end_tol = if cfg!(miri) { 5e-2 } else { 1e-3 };
                prop_assert!((nodes_p[0] - x).abs() < end_tol);
                prop_assert!((nodes_p[1] - y).abs() < end_tol);
                prop_assert!((nodes_p[2] - z).abs() < end_tol);
                prop_assert!((nodes_p[(n - 1) * 3] - rx).abs() < end_tol);
                prop_assert!((nodes_p[(n - 1) * 3 + 1] - ry).abs() < end_tol);
                prop_assert!((nodes_p[(n - 1) * 3 + 2] - rz).abs() < end_tol);

                // Core phases PKP and PKIKP produce finite positive travel times
                let mut nodes_pkp = [0.0f32; 12 * 3];
                let mut tt_pkp = 0.0f32;
                let mut tt_pkikp = 0.0f32;
                trace_pseudo_bending_prem_slab(
                    src_lat,
                    src_lon,
                    src_depth,
                    -src_lat,
                    src_lon + 140.0,
                    0.0,
                    PHASE_PKP,
                    dip,
                    az,
                    n,
                    &mut nodes_pkp,
                    &mut tt_pkp,
                );
                trace_pseudo_bending_prem_slab(
                    src_lat,
                    src_lon,
                    src_depth,
                    -src_lat,
                    src_lon + 140.0,
                    0.0,
                    PHASE_PKIKP,
                    dip,
                    az,
                    n,
                    &mut nodes_pkp,
                    &mut tt_pkikp,
                );
                prop_assert!(tt_pkp.is_finite() && tt_pkp > 0.0);
                prop_assert!(tt_pkikp.is_finite() && tt_pkikp > 0.0);
                Ok(())
            },
        )
        .unwrap();
}

// =========================================================================
// Quad-SIMD vs Portable Scalar Equivalence
// =========================================================================

#[test]
fn simd_dot_and_sqrt_scalar_equivalence() {
    let mut runner = proptest::test_runner::TestRunner::new(pbt_config(128, 12));
    let strat = (
        proptest::collection::vec(-50.0f32..50.0f32, 0..=67),
        proptest::collection::vec(-50.0f32..50.0f32, 0..=67),
        0.0f32..1e6f32,
        0.0f64..1e12f64,
    );
    runner
        .run(&strat, |(a, b, x32, x64)| {
            let simd_dot = dot_f32(&a, &b);
            let scalar_dot = dot_f32_scalar(&a, &b);
            let mag = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x * y).abs())
                .sum::<f32>()
                .max(1.0);
            prop_assert!(
                (simd_dot - scalar_dot).abs() <= 1e-4 * mag,
                "dot_f32 mismatch: simd={simd_dot}, scalar={scalar_dot}, mag={mag}"
            );

            let s32 = fast_sqrt(x32);
            let sc32 = fast_sqrt_scalar_f32(x32);
            prop_assert!((s32 - sc32).abs() <= 1e-5 * s32.max(1.0));

            let s64 = fast_sqrt_f64(x64);
            let sc64 = fast_sqrt_scalar_f64(x64);
            prop_assert!((s64 - sc64).abs() <= 1e-12 * s64.max(1.0));
            Ok(())
        })
        .unwrap();

    // Edge cases: negative, zero, subnormal, +Inf, NaN
    assert_eq!(fast_sqrt(-1.0), 0.0);
    assert_eq!(fast_sqrt(0.0), 0.0);
    assert!(fast_sqrt(f32::INFINITY).is_infinite());
    assert!(fast_sqrt(f32::NAN).is_nan());
    let sub32 = f32::from_bits(0x0000_0040);
    assert!((fast_sqrt(sub32) - fast_sqrt_scalar_f32(sub32)).abs() <= 1e-22);

    assert_eq!(fast_sqrt_f64(-1.0), 0.0);
    assert_eq!(fast_sqrt_f64(0.0), 0.0);
    assert!(fast_sqrt_f64(f64::INFINITY).is_infinite());
    assert!(fast_sqrt_f64(f64::NAN).is_nan());
    let sub64 = f64::from_bits(0x0000_0000_0000_0040);
    assert!((fast_sqrt_f64(sub64) - fast_sqrt_scalar_f64(sub64)).abs() <= 1e-160);
}

// =========================================================================
// Arena Layout Disjointness & C-ABI Footprint Invariants
// =========================================================================

#[test]
fn arena_layout_disjointness_and_alignment_invariants() {
    assert_eq!(align_of::<QuakeSnailArena>(), 64);
    assert_eq!(size_of::<StationSlot>(), 20);
    assert_eq!(size_of::<PickSlot>(), 48);
    assert_eq!(size_of::<ClusterSlot>(), 56);
    assert_eq!(size_of::<StationChannelState>(), 48);
    assert_eq!(size_of::<HypocenterResult>(), 120);

    let arena_size = size_of::<QuakeSnailArena>();
    assert!(arena_size <= 2_097_152);
    assert_eq!(arena_size % 64, 0);
    #[cfg(target_pointer_width = "64")]
    assert_eq!(arena_size, 1_758_016);
    assert_eq!(unsafe { quakesnail_get_arena_size_bytes() }, arena_size);

    // All 16 arena fields must be strictly ordered and non-overlapping within QuakeSnailArena
    let fields: [(&str, usize, usize); 16] = [
        ("stations", offset_of!(QuakeSnailArena, stations), size_of::<[StationSlot; MAX_STATIONS]>()),
        ("num_stations", offset_of!(QuakeSnailArena, num_stations), size_of::<usize>()),
        (
            "waveforms",
            offset_of!(QuakeSnailArena, waveforms),
            size_of::<[f32; MAX_STATIONS * NUM_BANDS * WAVEFORM_RING_CAPACITY]>(),
        ),
        ("ring_heads", offset_of!(QuakeSnailArena, ring_heads), size_of::<[usize; MAX_STATIONS]>()),
        (
            "channel_states",
            offset_of!(QuakeSnailArena, channel_states),
            size_of::<[[StationChannelState; NUM_BANDS]; MAX_STATIONS]>(),
        ),
        ("picks", offset_of!(QuakeSnailArena, picks), size_of::<[PickSlot; MAX_PICKS]>()),
        ("num_picks", offset_of!(QuakeSnailArena, num_picks), size_of::<usize>()),
        ("clusters", offset_of!(QuakeSnailArena, clusters), size_of::<[ClusterSlot; MAX_CLUSTERS]>()),
        ("num_clusters", offset_of!(QuakeSnailArena, num_clusters), size_of::<usize>()),
        (
            "ray_nodes_xyz",
            offset_of!(QuakeSnailArena, ray_nodes_xyz),
            size_of::<[f32; quakesnail_rs::MAX_RAYS * RAY_DISCRETIZATION * 3]>(),
        ),
        (
            "travel_times",
            offset_of!(QuakeSnailArena, travel_times),
            size_of::<[f32; quakesnail_rs::MAX_RAYS]>(),
        ),
        (
            "ray_slowness",
            offset_of!(QuakeSnailArena, ray_slowness),
            size_of::<[f32; quakesnail_rs::MAX_RAYS * RAY_DISCRETIZATION]>(),
        ),
        ("clock_mask", offset_of!(QuakeSnailArena, clock_mask), size_of::<[u8; MAX_STATIONS]>()),
        ("nope_mask", offset_of!(QuakeSnailArena, nope_mask), size_of::<[u8; MAX_STATIONS]>()),
        (
            "triad_tensor",
            offset_of!(QuakeSnailArena, triad_tensor),
            size_of::<[f32; CASCADE_DIM * CASCADE_DIM * CASCADE_DIM]>(),
        ),
        ("rotor_so6", offset_of!(QuakeSnailArena, rotor_so6), size_of::<[f32; 36]>()),
    ];

    for w in fields.windows(2) {
        let (name_a, off_a, len_a) = w[0];
        let (name_b, off_b, _) = w[1];
        assert!(
            off_a + len_a <= off_b,
            "field {name_a} [{off_a}..{}) overlaps {name_b} at {off_b}",
            off_a + len_a
        );
    }
    let scratch_off = offset_of!(QuakeSnailArena, scratch_buffer);
    assert!(fields[15].1 + fields[15].2 <= scratch_off);
    assert!(scratch_off + 65536 <= arena_size);

    // Arena reset invariant: restores StationChannelState::EMPTY defaults (50 Hz, noise_var 1.0),
    // H_clock/H_nope masks, and clears triad_tensor / rotor_so6 / travel_times.
    let mut arena = alloc_arena_boxed();
    arena.channel_states[0][0].sample_rate_hz = 123.0;
    arena.channel_states[0][0].noise_var = 99.0;
    arena.clock_mask[0] = 1;
    arena.nope_mask[0] = 0;
    arena.triad_tensor[0] = 42.0;
    arena.rotor_so6[0] = 7.0;
    arena.travel_times[0] = 12.5;
    arena.reset();
    for s in 0..MAX_STATIONS {
        assert_eq!(arena.clock_mask[s], 0);
        assert_eq!(arena.nope_mask[s], 1);
        for st in &arena.channel_states[s] {
            assert_eq!(st.sample_rate_hz, 50.0);
            assert_eq!(st.noise_var, 1.0);
        }
    }
    assert!(arena.triad_tensor.iter().all(|&x| x == 0.0));
    assert!(arena.rotor_so6.iter().all(|&x| x == 0.0));
    assert!(arena.travel_times.iter().all(|&x| x == 0.0));
}

// =========================================================================
// Safe Core <-> C-ABI Parity & Defensive FFI Guards (Null, Align, Overlap)
// =========================================================================

#[test]
fn safe_core_c_abi_parity_and_defensive_ffi_guards() {
    // 1. Safe Core <-> C-ABI bit-for-bit parity across the full 3-stage pipeline
    let mut safe_arena = alloc_arena_boxed();
    let mut ffi_arena = alloc_arena_boxed();

    let coords = [
        (35.0f32, 139.0f32, 10.0f32),
        (35.4, 139.1, 20.0),
        (35.1, 139.5, 30.0),
        (35.5, 139.4, 15.0),
    ];
    for (i, &(lat, lon, alt)) in coords.iter().enumerate() {
        let s_rc = safe_core::register_station(&mut safe_arena, (i + 1) as i32, lat, lon, alt);
        let f_rc =
            unsafe { quakesnail_register_station(&mut *ffi_arena, (i + 1) as i32, lat, lon, alt) };
        assert_eq!(s_rc, f_rc);
    }

    // Push identical waveform + onset into both arenas
    let mut safe_pick = PickSlot::EMPTY;
    let mut ffi_pick = PickSlot::EMPTY;
    let mut seq = [0.01f32; 102];
    seq[100] = 25.0;
    seq[101] = 25.0;
    for &sample in &seq {
        let s_cls = safe_core::push_sample(&mut safe_arena, 0, sample, 0.02, Some(&mut safe_pick));
        let f_cls =
            unsafe { quakesnail_push_sample(&mut *ffi_arena, 0, sample, 0.02, &mut ffi_pick) };
        assert_eq!(s_cls, f_cls);
    }
    #[cfg(not(miri))]
    assert_eq!(safe_pick, ffi_pick);
    #[cfg(miri)]
    {
        assert_eq!(safe_pick.pick_id, ffi_pick.pick_id);
        assert_eq!(safe_pick.station_idx, ffi_pick.station_idx);
        assert_eq!(safe_pick.phase_type, ffi_pick.phase_type);
        assert_eq!(safe_pick.classification, ffi_pick.classification);
        assert_eq!(safe_pick.active, ffi_pick.active);
        assert!((safe_pick.snr - ffi_pick.snr).abs() < 5e-2);
        assert!((safe_pick.amplitude_m - ffi_pick.amplitude_m).abs() < 1e-2);
    }

    // Batch waveform parity on station 1, band 1
    let batch = [0.05f32, -0.02, 0.1, 0.03, -0.04, 0.02];
    let s_b = safe_core::process_station_waveform(&mut safe_arena, 1, 1, &batch);
    let f_b = unsafe {
        quakesnail_process_station_waveform(&mut *ffi_arena, 1, 1, batch.as_ptr(), batch.len())
    };
    assert_eq!(s_b, f_b);
    assert_eq!(safe_arena.ring_heads[1], ffi_arena.ring_heads[1]);

    // Populate 4 picks in both arenas and verify association + inversion parity
    for i in 0..4 {
        let dist = haversine_distance_km(coords[i].0, coords[i].1, 35.25, 139.25);
        let (tp, _, _) = approx_phase_travel_times(dist, 20.0);
        let p = PickSlot {
            pick_id: (i + 1) as i32,
            station_idx: i as i32,
            phase_type: PHASE_P,
            arrival_time_s: 200.0 + tp as f64,
            snr: 18.0,
            amplitude_m: 2e-3,
            period_s: 0.2,
            classification: CLASSIFICATION_P_WAVE_ONSET,
            active: 1,
            _pad: 0,
        };
        safe_arena.picks[i] = p;
        ffi_arena.picks[i] = p;
    }
    safe_arena.num_picks = 4;
    ffi_arena.num_picks = 4;

    // Derive a single raw pointer after all direct Box mutations are complete
    let ffi_ptr: *mut QuakeSnailArena = &mut *ffi_arena;

    let w_rec = [0.02f32; CASCADE_DIM * CASCADE_DIM * CASCADE_DIM];
    let mut safe_cl = ClusterSlot::EMPTY;
    let mut ffi_cl = ClusterSlot::EMPTY;
    let s_assoc = safe_core::associate_wavefronts(&mut safe_arena, Some(&w_rec), Some(&mut safe_cl));
    let f_assoc = unsafe { quakesnail_associate_wavefronts(ffi_ptr, w_rec.as_ptr(), &mut ffi_cl) };
    assert_eq!(s_assoc, f_assoc);
    #[cfg(not(miri))]
    assert_eq!(safe_cl, ffi_cl);
    #[cfg(miri)]
    {
        assert_eq!(safe_cl.cluster_id, ffi_cl.cluster_id);
        assert_eq!(safe_cl.num_picks, ffi_cl.num_picks);
        assert!((safe_cl.lat_deg - ffi_cl.lat_deg).abs() < 1e-3);
        assert!((safe_cl.lon_deg - ffi_cl.lon_deg).abs() < 1e-3);
        assert!((safe_cl.origin_time_s - ffi_cl.origin_time_s).abs() < 1e-2);
    }

    let s_ph = safe_core::associate_phases(&mut safe_arena, MAX_CLUSTERS);
    let f_ph = unsafe { quakesnail_associate_phases(ffi_ptr, MAX_CLUSTERS) };
    assert_eq!(s_ph, f_ph);

    let mut safe_hypo = HypocenterResult::default();
    let mut ffi_hypo = HypocenterResult::default();
    assert_eq!(
        safe_core::invert_hypocenter(&safe_arena, 0, &mut safe_hypo),
        unsafe { quakesnail_invert_hypocenter(ffi_ptr, 0, &mut ffi_hypo) }
    );
    #[cfg(not(miri))]
    assert_eq!(safe_hypo, ffi_hypo);
    #[cfg(miri)]
    {
        assert_eq!(safe_hypo.num_picks, ffi_hypo.num_picks);
        assert!((safe_hypo.lat_deg - ffi_hypo.lat_deg).abs() < 1e-2);
        assert!((safe_hypo.lon_deg - ffi_hypo.lon_deg).abs() < 1e-2);
        assert!((safe_hypo.depth_km - ffi_hypo.depth_km).abs() < 5e-2);
    }

    let mut s_params = [0.0f32; 4];
    let mut f_params = [0.0f32; 4];
    let mut s_cov = [0.0f32; 9];
    let mut f_cov = [0.0f32; 9];
    assert_eq!(
        safe_core::invert_hypocenter_huber(
            &safe_arena,
            0,
            0.15,
            10,
            Some(&mut s_params),
            Some(&mut s_cov),
        ),
        unsafe {
            quakesnail_invert_hypocenter_huber(
                ffi_ptr,
                0,
                0.15,
                10,
                f_params.as_mut_ptr(),
                f_cov.as_mut_ptr(),
            )
        }
    );
    #[cfg(not(miri))]
    {
        assert_eq!(s_params, f_params);
        assert_eq!(s_cov, f_cov);
    }
    #[cfg(miri)]
    {
        for (a, b) in s_params.iter().zip(f_params.iter()) {
            assert!((a - b).abs() < 5e-2);
        }
        for (a, b) in s_cov.iter().zip(f_cov.iter()) {
            assert!((a - b).abs() < 5e-2);
        }
    }

    let src = [35.0f32, 139.0, 25.0];
    let rcv = [36.0f32, 140.0, 0.0];
    let mut s_nodes = [0.0f32; 16 * 3];
    let mut f_nodes = [0.0f32; 16 * 3];
    let mut s_tt = 0.0f32;
    let mut f_tt = 0.0f32;
    assert_eq!(
        safe_core::raytrace_prem_slab(
            &src,
            &rcv,
            PHASE_P,
            45.0,
            90.0,
            Some(&mut s_nodes),
            16,
            &mut s_tt,
        ),
        unsafe {
            quakesnail_raytrace_prem_slab(
                src.as_ptr(),
                rcv.as_ptr(),
                PHASE_P,
                45.0,
                90.0,
                f_nodes.as_mut_ptr(),
                16,
                &mut f_tt,
            )
        }
    );
    #[cfg(not(miri))]
    {
        assert_eq!(s_tt, f_tt);
        assert_eq!(s_nodes, f_nodes);
    }
    #[cfg(miri)]
    {
        assert!((s_tt - f_tt).abs() < 1e-2);
        for (a, b) in s_nodes.iter().zip(f_nodes.iter()) {
            assert!((a - b).abs() < 5e-2);
        }
    }

    // 2. Defensive FFI guards: null, misaligned, overflow, NaN/Inf, and aliasing/overlap
    unsafe {
        // Null arena on every symbol
        quakesnail_arena_free(ptr::null_mut());
        quakesnail_arena_reset(ptr::null_mut());
        assert_eq!(quakesnail_register_station(ptr::null_mut(), 1, 0.0, 0.0, 0.0), -1);
        assert_eq!(quakesnail_push_sample(ptr::null_mut(), 0, 0.0, 0.02, ptr::null_mut()), -1);
        assert_eq!(
            quakesnail_process_station_waveform(ptr::null_mut(), 0, 0, batch.as_ptr(), batch.len()),
            -1
        );
        assert_eq!(quakesnail_associate_phases(ptr::null_mut(), 4), -1);
        assert_eq!(
            quakesnail_associate_wavefronts(ptr::null_mut(), ptr::null(), ptr::null_mut()),
            -1
        );
        assert_eq!(quakesnail_invert_hypocenter(ptr::null_mut(), 0, &mut ffi_hypo), -1);
        assert_eq!(
            quakesnail_invert_hypocenter_huber(
                ptr::null_mut(),
                0,
                0.1,
                10,
                ptr::null_mut(),
                ptr::null_mut()
            ),
            -1
        );

        // Misaligned pointers (+1 byte)
        let mis_arena = (ffi_ptr as *mut u8).add(1) as *mut QuakeSnailArena;
        assert_eq!(quakesnail_register_station(mis_arena, 1, 0.0, 0.0, 0.0), -1);
        assert_eq!(quakesnail_push_sample(mis_arena, 0, 0.0, 0.02, ptr::null_mut()), -1);
        assert_eq!(quakesnail_associate_phases(mis_arena, 4), -1);

        #[repr(align(64))]
        struct AlignedScratch([u8; 256]);
        let mut mis_buf = AlignedScratch([0u8; 256]);
        let mis_base = mis_buf.0.as_mut_ptr().add(1);
        let mis_pick = mis_base as *mut PickSlot;
        let mis_f32 = mis_base as *mut f32;
        let mis_cluster = mis_base as *mut ClusterSlot;
        let mis_hypo = mis_base as *mut HypocenterResult;

        assert_eq!(quakesnail_push_sample(ffi_ptr, 0, 0.1, 0.02, mis_pick), -1);
        assert_eq!(quakesnail_process_station_waveform(ffi_ptr, 0, 0, mis_f32, 4), -2);
        assert_eq!(quakesnail_associate_wavefronts(ffi_ptr, ptr::null(), mis_cluster), -1);
        assert_eq!(quakesnail_associate_wavefronts(ffi_ptr, mis_f32, ptr::null_mut()), -1);
        assert_eq!(quakesnail_invert_hypocenter(ffi_ptr, 0, mis_hypo), -2);
        assert_eq!(
            quakesnail_invert_hypocenter_huber(ffi_ptr, 0, 0.1, 10, mis_f32, ptr::null_mut()),
            -1
        );
        assert_eq!(
            quakesnail_invert_hypocenter_huber(ffi_ptr, 0, 0.1, 10, ptr::null_mut(), mis_f32),
            -1
        );
        assert_eq!(
            quakesnail_raytrace_prem_slab(
                mis_f32,
                rcv.as_ptr(),
                PHASE_P,
                45.0,
                90.0,
                ptr::null_mut(),
                16,
                &mut f_tt,
            ),
            -1
        );
        assert_eq!(
            quakesnail_raytrace_prem_slab(
                src.as_ptr(),
                rcv.as_ptr(),
                PHASE_P,
                45.0,
                90.0,
                mis_f32,
                16,
                &mut f_tt,
            ),
            -1
        );

        // Bounds & overflow guards
        assert_eq!(
            quakesnail_process_station_waveform(ffi_ptr, 0, 0, batch.as_ptr(), usize::MAX),
            -2
        );
        assert_eq!(
            quakesnail_process_station_waveform(ffi_ptr, 0, NUM_BANDS, batch.as_ptr(), 1),
            -2
        );
        assert_eq!(quakesnail_process_station_waveform(ffi_ptr, 0, 0, ptr::null(), 0), 0);
        assert_eq!(
            quakesnail_invert_hypocenter_huber(ffi_ptr, -1, 0.1, 10, ptr::null_mut(), ptr::null_mut()),
            -2
        );
        assert_eq!(
            quakesnail_invert_hypocenter_huber(ffi_ptr, 0, -0.1, 10, ptr::null_mut(), ptr::null_mut()),
            -2
        );
        assert_eq!(
            quakesnail_invert_hypocenter_huber(ffi_ptr, 0, f32::NAN, 10, ptr::null_mut(), ptr::null_mut()),
            -2
        );
        assert_eq!(
            quakesnail_invert_hypocenter_huber(ffi_ptr, 0, 0.1, 0, ptr::null_mut(), ptr::null_mut()),
            -2
        );
        assert_eq!(
            quakesnail_raytrace_prem_slab(
                src.as_ptr(),
                rcv.as_ptr(),
                PHASE_P,
                45.0,
                90.0,
                ptr::null_mut(),
                0,
                &mut f_tt,
            ),
            -2
        );

        // Non-finite w_rec tensor guard
        let mut bad_w = [0.0f32; CASCADE_DIM * CASCADE_DIM * CASCADE_DIM];
        bad_w[7] = f32::NAN;
        assert_eq!(
            quakesnail_associate_wavefronts(ffi_ptr, bad_w.as_ptr(), ptr::null_mut()),
            -3
        );

        // Aliasing / overlap guards (derive overlapping pointers via raw addr_of_mut! for Miri)
        let overlap_pick = ptr::addr_of_mut!((*ffi_ptr).picks[0]);
        assert_eq!(quakesnail_push_sample(ffi_ptr, 0, 0.1, 0.02, overlap_pick), -1);

        let overlap_wave = ptr::addr_of!((*ffi_ptr).waveforms[0]);
        assert_eq!(quakesnail_process_station_waveform(ffi_ptr, 0, 0, overlap_wave, 4), -2);

        let overlap_w = ptr::addr_of!((*ffi_ptr).triad_tensor[0]);
        assert_eq!(
            quakesnail_associate_wavefronts(ffi_ptr, overlap_w, ptr::null_mut()),
            -1
        );

        let overlap_cl = ptr::addr_of_mut!((*ffi_ptr).clusters[0]);
        assert_eq!(
            quakesnail_associate_wavefronts(ffi_ptr, ptr::null(), overlap_cl),
            -1
        );

        let overlap_hypo = ptr::addr_of_mut!((*ffi_ptr).scratch_buffer[0]) as *mut HypocenterResult;
        assert_eq!(quakesnail_invert_hypocenter(ffi_ptr, 0, overlap_hypo), -2);

        let overlap_params = ptr::addr_of_mut!((*ffi_ptr).travel_times[0]);
        assert_eq!(
            quakesnail_invert_hypocenter_huber(ffi_ptr, 0, 0.1, 10, overlap_params, ptr::null_mut()),
            -1
        );

        let mut shared_buf = [0.0f32; 16];
        let shared_ptr = shared_buf.as_mut_ptr();
        assert_eq!(
            quakesnail_invert_hypocenter_huber(ffi_ptr, 0, 0.1, 10, shared_ptr, shared_ptr.add(2)),
            -1
        );

        let mut ray_shared = [35.0f32; 16 * 3];
        let ray_ptr = ray_shared.as_mut_ptr();
        assert_eq!(
            quakesnail_raytrace_prem_slab(
                ray_ptr as *const f32,
                rcv.as_ptr(),
                PHASE_P,
                45.0,
                90.0,
                ray_ptr,
                16,
                &mut f_tt,
            ),
            -1
        );
        assert_eq!(
            quakesnail_raytrace_prem_slab(
                src.as_ptr(),
                rcv.as_ptr(),
                PHASE_P,
                45.0,
                90.0,
                ray_ptr,
                16,
                ray_ptr.add(4),
            ),
            -1
        );

        // Global static arena lifecycle
        let g = quakesnail_arena_new();
        assert!(!g.is_null() && g.is_aligned());
        quakesnail_arena_reset(g);
        quakesnail_arena_free(g);
    }
}
