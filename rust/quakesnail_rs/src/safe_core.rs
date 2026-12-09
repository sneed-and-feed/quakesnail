//! Safe Rust computational & arena state-machine core for `quakesnail_rs`.
//!
//! Strictly `#![forbid(unsafe_code)]`. All C-ABI entrypoints in `crate::lib`
//! validate raw pointers, alignment, bounds/overflow, and non-overlap, then
//! delegate directly to the pure safe kernels here and in `filter`, `associate`,
//! and `invert` (all of which also enforce `#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use crate::{
    associate, filter, invert, ClusterSlot, HypocenterResult, PickSlot, QuakeSnailArena,
    StationSlot, CASCADE_DIM, CLASSIFICATION_GLINT_REJECTED, CLASSIFICATION_NOMINAL,
    CLASSIFICATION_PENDING_IMPULSE, CLASSIFICATION_P_WAVE_ONSET, MAX_CLUSTERS, MAX_PICKS,
    MAX_STATIONS, NUM_BANDS, PHASE_P, RAY_DISCRETIZATION, WAVEFORM_RING_CAPACITY,
};

pub use crate::associate::{
    approx_phase_travel_times, associate_picks_in_arena, evaluate_so_c_triad,
    haversine_distance_km, triad_tie_break_margin,
};
pub use crate::filter::{
    beltrami_metric, check_microseism_autocorrelation, get_default_band_coeffs, morse_impulse,
    process_channel_sample, BiquadCoeffs, PickEvent,
};
pub use crate::invert::{
    compute_so6_kelvin_mandel_rotor, invert_4x4_sym, invert_cluster_hypocenter,
    lat_lon_depth_to_cartesian, prem_vp_kms, prem_vs_kms, trace_pseudo_bending_prem_slab,
    velocity_3d_p,
};

/// 1D Huber influence / derivative clipping function `psi_eps(r) = max(-eps, min(eps, r))`
/// matching `QuakeSnail.Formalization.huberPsi` in `formalization/OcclusionTriad.lean`.
#[inline(always)]
pub fn huber_psi(eps: f32, r: f32) -> f32 {
    r.clamp(-eps, eps)
}

/// Damped Huber objective gradient `g * psi_eps(g * m - b) + damp * m`
/// matching `QuakeSnail.Formalization.dampedHuberGrad` in `formalization/OcclusionTriad.lean`.
#[inline(always)]
pub fn damped_huber_grad(g: f32, b: f32, damp: f32, eps: f32, m: f32) -> f32 {
    g * huber_psi(eps, g * m - b) + damp * m
}

/// Registers a new seismic station slot in `arena`.
///
/// Returns assigned station index `[0, MAX_STATIONS)`, `-2` if full, or `-3` on non-finite coordinates.
pub fn register_station(
    arena: &mut QuakeSnailArena,
    station_id: i32,
    lat_deg: f32,
    lon_deg: f32,
    alt_m: f32,
) -> i32 {
    if !lat_deg.is_finite() || !lon_deg.is_finite() || !alt_m.is_finite() {
        return -3;
    }
    if (arena.num_stations as usize) >= MAX_STATIONS {
        return -2;
    }
    let idx = arena.num_stations as usize;
    arena.stations[idx] = StationSlot {
        station_id,
        lat_deg,
        lon_deg,
        alt_m,
        active: 1,
    };
    for st in &mut arena.channel_states[idx] {
        st.sample_rate_hz = 50.0;
        st.noise_var = 1.0;
    }
    arena.num_stations += 1;
    idx as i32
}

/// Pushes a single raw waveform sample through all 3 filter bands, 3-point discrete Morse
/// impulse gating, 1-sample causal deferral, and periodic microseism quarantine.
pub fn push_sample(
    arena: &mut QuakeSnailArena,
    station_idx: i32,
    raw_sample: f32,
    dt: f32,
    mut out_pick: Option<&mut PickSlot>,
) -> i32 {
    if station_idx < 0 {
        return -2;
    }
    let s_idx = station_idx as usize;
    if s_idx >= (arena.num_stations as usize) || s_idx >= MAX_STATIONS {
        return -2;
    }

    let fs = if dt.is_finite() && dt > 0.0 {
        (1.0 / dt).clamp(1.0, 1000.0)
    } else {
        50.0
    };
    let head = (arena.ring_heads[s_idx] as usize) % WAVEFORM_RING_CAPACITY;
    let is_quar = arena.clock_mask[s_idx] != 0;

    let mut emitted_class = CLASSIFICATION_NOMINAL;

    for band in 0..NUM_BANDS {
        let coeffs = filter::get_default_band_coeffs(band, fs);
        let event = filter::process_channel_sample(
            raw_sample,
            &coeffs,
            &mut arena.channel_states[s_idx][band],
            is_quar,
        );

        let buf_offset = (s_idx * NUM_BANDS + band) * WAVEFORM_RING_CAPACITY;
        arena.waveforms[buf_offset + head] = event.sample_val;

        if event.classification == CLASSIFICATION_P_WAVE_ONSET && band == 0 {
            emitted_class = CLASSIFICATION_P_WAVE_ONSET;
            let p_idx = arena.num_picks as usize;
            let pick = PickSlot {
                pick_id: (p_idx + 1) as i32,
                station_idx,
                phase_type: PHASE_P,
                arrival_time_s: 0.0,
                snr: event.snr,
                amplitude_m: event.amplitude,
                period_s: event.period_s,
                classification: CLASSIFICATION_P_WAVE_ONSET,
                active: 1,
                _pad: 0,
            };
            if p_idx < MAX_PICKS {
                arena.picks[p_idx] = pick;
                arena.num_picks += 1;
            }
            if let Some(dst) = out_pick.as_deref_mut() {
                *dst = pick;
            }
        } else if event.classification == CLASSIFICATION_GLINT_REJECTED && band == 0 {
            emitted_class = CLASSIFICATION_GLINT_REJECTED;
        } else if event.classification == CLASSIFICATION_PENDING_IMPULSE
            && emitted_class == CLASSIFICATION_NOMINAL
        {
            emitted_class = CLASSIFICATION_PENDING_IMPULSE;
        }
    }

    arena.ring_heads[s_idx] = ((head + 1) % WAVEFORM_RING_CAPACITY) as u64;

    // Check microseism periodic autocorrelation every 64 samples
    if head.is_multiple_of(64) {
        let max_r = filter::check_microseism_autocorrelation(
            &arena.waveforms,
            s_idx,
            1,
            head,
            WAVEFORM_RING_CAPACITY,
        );
        if max_r > 0.85 {
            arena.clock_mask[s_idx] = 1;
            arena.nope_mask[s_idx] = 0;
        } else {
            arena.clock_mask[s_idx] = 0;
            arena.nope_mask[s_idx] = 1;
        }
    }

    emitted_class
}

/// Processes a contiguous batch of raw waveform samples across all 3 bands in one native call,
/// maintaining exact sample-for-sample parity with [`push_sample`] and stamping arrival times.
pub fn push_samples_batch(
    arena: &mut QuakeSnailArena,
    station_idx: i32,
    samples: &[f32],
    start_time_s: f64,
    dt: f32,
    out_picks: &mut [PickSlot],
) -> (i32, u32) {
    if station_idx < 0 {
        return (-2, 0);
    }
    let s_idx = station_idx as usize;
    if s_idx >= (arena.num_stations as usize) || s_idx >= MAX_STATIONS {
        return (-2, 0);
    }
    if samples.is_empty() {
        return (CLASSIFICATION_NOMINAL, 0);
    }

    let dt_eff = if dt.is_finite() && dt > 0.0 {
        (dt as f64).clamp(1e-3, 1.0)
    } else {
        0.02_f64
    };
    let mut last_class = CLASSIFICATION_NOMINAL;
    let mut emitted_count: u32 = 0;

    for (i, &raw_sample) in samples.iter().enumerate() {
        let mut pick_slot = PickSlot::EMPTY;
        let prev_num_picks = arena.num_picks as usize;
        last_class = push_sample(arena, station_idx, raw_sample, dt, Some(&mut pick_slot));
        if pick_slot.active != 0 {
            let arrival_t = start_time_s + (i as f64) * dt_eff;
            pick_slot.arrival_time_s = arrival_t;
            if prev_num_picks < MAX_PICKS && (arena.num_picks as usize) > prev_num_picks {
                arena.picks[prev_num_picks].arrival_time_s = arrival_t;
            }
            let idx = emitted_count as usize;
            if idx < out_picks.len() {
                out_picks[idx] = pick_slot;
            }
            emitted_count = emitted_count.saturating_add(1);
        }
    }

    (last_class, emitted_count)
}

/// Processes a contiguous slice of waveform samples for a given station and filter band.
pub fn process_station_waveform(
    arena: &mut QuakeSnailArena,
    station_idx: usize,
    band_idx: usize,
    samples: &[f32],
) -> i32 {
    if station_idx >= (arena.num_stations as usize) || station_idx >= MAX_STATIONS || band_idx >= NUM_BANDS {
        return -2;
    }
    if samples.is_empty() {
        return CLASSIFICATION_NOMINAL;
    }

    let fs = arena.channel_states[station_idx][band_idx].sample_rate_hz;
    let coeffs = filter::get_default_band_coeffs(band_idx, fs);
    let is_quar = arena.clock_mask[station_idx] != 0;

    let mut last_class = CLASSIFICATION_NOMINAL;
    for &s in samples {
        let event = filter::process_channel_sample(
            s,
            &coeffs,
            &mut arena.channel_states[station_idx][band_idx],
            is_quar,
        );
        let head = (arena.ring_heads[station_idx] as usize) % WAVEFORM_RING_CAPACITY;
        let buf_offset = (station_idx * NUM_BANDS + band_idx) * WAVEFORM_RING_CAPACITY;
        arena.waveforms[buf_offset + head] = event.sample_val;
        arena.ring_heads[station_idx] = ((head + 1) % WAVEFORM_RING_CAPACITY) as u64;
        last_class = event.classification;
    }

    last_class
}

/// Associates recorded phase picks into earthquake clusters using the arena's `so(C)` triad tensor.
pub fn associate_phases(arena: &mut QuakeSnailArena, _max_clusters: usize) -> i32 {
    let mut num_clusters_usize = arena.num_clusters as usize;
    let res = associate::associate_picks_in_arena(
        &mut arena.picks,
        arena.num_picks as usize,
        &mut arena.clusters,
        &mut num_clusters_usize,
        &arena.stations,
        &arena.triad_tensor,
    );
    arena.num_clusters = num_clusters_usize as u64;
    res
}

/// Associates wavefronts with an optional caller-supplied 8x8x8 `so(C)` cascade tensor.
///
/// Returns `-3` if `w_rec` has wrong length or contains any non-finite value.
pub fn associate_wavefronts(
    arena: &mut QuakeSnailArena,
    w_rec: Option<&[f32]>,
    out_cluster: Option<&mut ClusterSlot>,
) -> i32 {
    if let Some(w_slice) = w_rec {
        if w_slice.len() != CASCADE_DIM * CASCADE_DIM * CASCADE_DIM
            || w_slice.iter().any(|v| !v.is_finite())
        {
            return -3;
        }
        arena.triad_tensor.copy_from_slice(w_slice);
    }

    let mut num_clusters_usize = arena.num_clusters as usize;
    let res = associate::associate_picks_in_arena(
        &mut arena.picks,
        arena.num_picks as usize,
        &mut arena.clusters,
        &mut num_clusters_usize,
        &arena.stations,
        &arena.triad_tensor,
    );
    arena.num_clusters = num_clusters_usize as u64;
    if res > 0 && arena.num_clusters > 0 {
        if let Some(dst) = out_cluster {
            *dst = arena.clusters[(arena.num_clusters as usize) - 1];
        }
    }
    res
}

/// Runs Fibonacci-sphere seeding and damped Huber-IRLS 3D hypocenter inversion for `cluster_idx`.
pub fn invert_hypocenter(
    arena: &QuakeSnailArena,
    cluster_idx: usize,
    out_hypo: &mut HypocenterResult,
) -> i32 {
    if cluster_idx >= (arena.num_clusters as usize) || cluster_idx >= MAX_CLUSTERS {
        return -2;
    }
    invert::invert_cluster_hypocenter(
        &arena.picks,
        arena.num_picks as usize,
        &arena.clusters[cluster_idx],
        &arena.stations,
        0.1,
        12,
        out_hypo,
    )
}

/// Runs damped Huber-IRLS hypocenter inversion with explicit ridge parameter and iteration budget.
pub fn invert_hypocenter_huber(
    arena: &QuakeSnailArena,
    cluster_idx: i32,
    lambda_ridge: f32,
    max_iter: i32,
    out_lat_lon_depth_time: Option<&mut [f32; 4]>,
    out_covariance_3x3: Option<&mut [f32; 9]>,
) -> i32 {
    if cluster_idx < 0 || !lambda_ridge.is_finite() || lambda_ridge < 0.0 || max_iter <= 0 {
        return -2;
    }
    let c_idx = cluster_idx as usize;
    if c_idx >= (arena.num_clusters as usize) || c_idx >= MAX_CLUSTERS {
        return -2;
    }

    let mut hypo_res = HypocenterResult::default();
    let ret = invert::invert_cluster_hypocenter(
        &arena.picks,
        arena.num_picks as usize,
        &arena.clusters[c_idx],
        &arena.stations,
        lambda_ridge,
        max_iter,
        &mut hypo_res,
    );
    if ret == 0 {
        if let Some(out_params) = out_lat_lon_depth_time {
            out_params[0] = hypo_res.lat_deg;
            out_params[1] = hypo_res.lon_deg;
            out_params[2] = hypo_res.depth_km;
            out_params[3] = hypo_res.origin_time_s as f32;
        }
        if let Some(out_cov) = out_covariance_3x3 {
            // Copy 3x3 spatial block from 4x4 covariance matrix
            out_cov[0] = hypo_res.cov_matrix[0];
            out_cov[1] = hypo_res.cov_matrix[1];
            out_cov[2] = hypo_res.cov_matrix[2];
            out_cov[3] = hypo_res.cov_matrix[4];
            out_cov[4] = hypo_res.cov_matrix[5];
            out_cov[5] = hypo_res.cov_matrix[6];
            out_cov[6] = hypo_res.cov_matrix[8];
            out_cov[7] = hypo_res.cov_matrix[9];
            out_cov[8] = hypo_res.cov_matrix[10];
        }
    }
    ret
}

/// Computes 3D minimum-time pseudo-bending raytracing across 1D PREM + 3D subducting slab + plume.
#[allow(clippy::too_many_arguments)]
pub fn raytrace_prem_slab(
    src_xyz: &[f32; 3],
    rcv_xyz: &[f32; 3],
    phase: i32,
    slab_dip_deg: f32,
    slab_azimuth_deg: f32,
    out_ray_xyz: Option<&mut [f32]>,
    num_nodes: i32,
    out_travel_time: &mut f32,
) -> i32 {
    if !slab_dip_deg.is_finite() || !slab_azimuth_deg.is_finite() || num_nodes <= 0 {
        return -2;
    }
    if src_xyz.iter().any(|v| !v.is_finite()) || rcv_xyz.iter().any(|v| !v.is_finite()) {
        return -2;
    }

    let n = num_nodes.clamp(8, RAY_DISCRETIZATION as i32) as usize;
    let mut nodes_buf = [0.0f32; RAY_DISCRETIZATION * 3];
    let mut tt = 0.0f32;

    invert::trace_pseudo_bending_prem_slab(
        src_xyz[0],
        src_xyz[1],
        src_xyz[2],
        rcv_xyz[0],
        rcv_xyz[1],
        rcv_xyz[2],
        phase,
        slab_dip_deg,
        slab_azimuth_deg,
        n,
        &mut nodes_buf[..n * 3],
        &mut tt,
    );

    if let Some(out_slice) = out_ray_xyz {
        if out_slice.len() < n * 3 {
            return -2;
        }
        out_slice[..n * 3].copy_from_slice(&nodes_buf[..n * 3]);
    }
    *out_travel_time = tt;
    0
}
