//! quakesnail_rs: Allocation-free `#[no_std]` Rust SIMD seismic engine kernel.
//!
//! Architecture (Tier 1 Safe Core / Thin FFI Shell):
//! - `safe_core`, `filter`, `associate`, `invert`, `math`: `#![forbid(unsafe_code)]`
//!   pure computational and state-machine kernels operating on safe slices/references.
//! - `simd`: isolated Quad-SIMD leaf helpers gated on compile-time `target_feature`
//!   flags (`avx2` + `fma`, `sse2`, `neon`, `simd128`) with portable scalar fallbacks.
//! - `lib`: thin `extern "C"` FFI shell enforcing null, alignment (`is_aligned()`),
//!   bounds/overflow (`checked_mul`), and pointer non-overlap guards before delegating
//!   to `safe_core`.
//!
//! Grounded in peer-reviewed literature and machine-checked formalization (`OcclusionTriad.lean`):
//! 1. Multi-band biquads (2-5 Hz, 0.4-5 Hz, 0.01-5 Hz) with Direct Form II Transposed.
//! 2. Beltrami exterior-curl spike preservation.
//! 3. 3-point discrete Morse impulse gating (Delta_- v * Delta_+ v > 0).
//! 4. 1-sample causal deferral state machine (pending_impulse -> glint_rejected vs p_wave_onset).
//! 5. Stationary microseism quarantine (H_clock (+) H_nope).
//! 6. Deterministic so(C) skew-symmetric triad tie-breaking with 0.000e+00 spherical radial drift.
//! 7. 3D pseudo-bending raytracing across 1D PREM + 3D subducting slab + mantle plume.
//! 8. SO(6) Kelvin-Mandel stiffness tensor rotors preserving elastic energy and trace.
//! 9. Coarse-to-fine Fibonacci sphere seeding + damped Huber-IRLS without 10 km depth collapse.
//! 10. Cache-resident flat static arena strictly <= 2_097_152 bytes (< 2.0 MB SRAM limit).

#![cfg_attr(not(any(feature = "std", test)), no_std)]

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler")
))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!("ud2", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("brk #1", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::unreachable();
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(feature = "external-panic-handler"),
    not(windows),
    not(target_arch = "wasm32")
))]
#[export_name = "rust_eh_personality"]
pub extern "C" fn quakesnail_eh_personality() {}

#[cfg(all(not(feature = "std"), not(test), target_vendor = "apple"))]
#[link(name = "System")]
extern "C" {}

#[cfg(any(feature = "std", test))]
extern crate std;

use core::cell::UnsafeCell;

pub mod associate;
pub mod filter;
pub mod invert;
pub mod math;
pub mod safe_core;
mod simd;

pub use math::*;

// --- Constants ---
pub const MAX_STATIONS: usize = 256;
pub const WAVEFORM_RING_CAPACITY: usize = 512; // 512 samples per band (~10-25 s @ 20-50 Hz)
pub const NUM_BANDS: usize = 3; // Band 0: 2-5Hz, Band 1: 0.4-5Hz, Band 2: 0.01-5Hz
pub const MAX_PICKS: usize = 128;
pub const MAX_CLUSTERS: usize = 16;
pub const MAX_RAYS: usize = 64;
pub const RAY_DISCRETIZATION: usize = 64; // 64 nodes per 3D bent ray
pub const CASCADE_DIM: usize = 8;

pub const CLASSIFICATION_NOMINAL: i32 = 0;
pub const CLASSIFICATION_PENDING_IMPULSE: i32 = 1;
pub const CLASSIFICATION_P_WAVE_ONSET: i32 = 2;
pub const CLASSIFICATION_GLINT_REJECTED: i32 = 3;
pub const CLASSIFICATION_STEP_MANEUVER: i32 = 4;

pub const PHASE_P: i32 = 0;
pub const PHASE_S: i32 = 1;
pub const PHASE_PKP: i32 = 2;
pub const PHASE_PKIKP: i32 = 3;
pub const PHASE_PMP: i32 = 4;
pub const PHASE_PCP: i32 = 5;

const W_REC_LEN: usize = CASCADE_DIM * CASCADE_DIM * CASCADE_DIM;

// --- C-ABI Data Structures ---

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StationSlot {
    pub station_id: i32,
    pub lat_deg: f32,
    pub lon_deg: f32,
    pub alt_m: f32,
    pub active: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PickSlot {
    pub pick_id: i32,
    pub station_idx: i32,
    pub phase_type: i32, // 0: P, 1: S, 2: PKP, 3: PKIKP
    pub arrival_time_s: f64,
    pub snr: f32,
    pub amplitude_m: f32,
    pub period_s: f32,
    pub classification: i32,
    pub active: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClusterSlot {
    pub cluster_id: i32,
    pub lat_deg: f32,
    pub lon_deg: f32,
    pub depth_km: f32,
    pub origin_time_s: f64,
    pub mag_default: f32,
    pub mag_low: f32,
    pub mag_ultralow: f32,
    pub num_picks: i32,
    pub residual_rms_s: f32,
    pub active: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StationChannelState {
    pub sta: f32,
    pub lta: f32,
    pub ratio: f32,
    pub gate_state: i32,
    pub pending_val: f32,
    pub last_sample: f32,
    pub prev_sample: f32,
    pub sample_rate_hz: f32,
    pub d1: f32,
    pub d2: f32,
    pub noise_var: f32,
    pub impulse_counter: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HypocenterResult {
    pub lat_deg: f32,
    pub lon_deg: f32,
    pub depth_km: f32,
    pub origin_time_s: f64,
    pub mag_default: f32,
    pub mag_low: f32,
    pub mag_ultralow: f32,
    pub semi_major_km: f32,
    pub semi_minor_km: f32,
    pub depth_error_km: f32,
    pub residual_rms_s: f32,
    pub num_picks: i32,
    pub cov_matrix: [f32; 16], // 4x4 parameter covariance matrix
}

/// Static Pre-Allocated Seismic Arena (< 2.0 MB SRAM)
/// Uses explicit fixed-width `u64` counters/indices for exact 32-bit WASM32 / 64-bit native ABI parity.
#[repr(C, align(64))]
pub struct QuakeSnailArena {
    // 1. Station Registry: 256 stations * 20 B = 5,120 B
    pub stations: [StationSlot; MAX_STATIONS],
    pub num_stations: u64,

    // 2. Waveform Ring-Buffers: 256 stations * 3 bands * 512 samples * 4 B = 1,572,864 B (1.50 MB)
    pub waveforms: [f32; MAX_STATIONS * NUM_BANDS * WAVEFORM_RING_CAPACITY],
    pub ring_heads: [u64; MAX_STATIONS],

    // 3. Station Processing States: 256 * 3 bands * 48 B = 36,864 B
    pub channel_states: [[StationChannelState; NUM_BANDS]; MAX_STATIONS],

    // 4. Detected Picks Pool: 128 picks * 48 B = 6,144 B
    pub picks: [PickSlot; MAX_PICKS],
    pub num_picks: u64,

    // 5. Active Earthquake Clusters: 16 clusters * 56 B = 896 B
    pub clusters: [ClusterSlot; MAX_CLUSTERS],
    pub num_clusters: u64,

    // 6. Ray Coordinates & Inversion Scratchpad:
    // 64 rays * 64 nodes * 3 floats * 4 B = 49,152 B
    pub ray_nodes_xyz: [f32; MAX_RAYS * RAY_DISCRETIZATION * 3],
    pub travel_times: [f32; MAX_RAYS],
    pub ray_slowness: [f32; MAX_RAYS * RAY_DISCRETIZATION],

    // 7. Stationary Microseism Splitter Masks (H_clock vs H_nope): 256 stations * 2 = 512 B
    pub clock_mask: [u8; MAX_STATIONS],
    pub nope_mask: [u8; MAX_STATIONS],

    // 8. Triad Associator & SO(6) Stiffness Rotor Scratch: 8x8x8 * 4 B = 2,048 B
    pub triad_tensor: [f32; CASCADE_DIM * CASCADE_DIM * CASCADE_DIM],
    pub rotor_so6: [f32; 36], // 6x6 Kelvin-Mandel rotor

    // 9. General Scratch Buffer for SIMD batching: 65,536 B (64 KB)
    pub scratch_buffer: [u8; 65536],
}

impl StationSlot {
    pub const EMPTY: Self = Self {
        station_id: 0,
        lat_deg: 0.0,
        lon_deg: 0.0,
        alt_m: 0.0,
        active: 0,
    };
}

impl PickSlot {
    pub const EMPTY: Self = Self {
        pick_id: 0,
        station_idx: 0,
        phase_type: 0,
        arrival_time_s: 0.0,
        snr: 0.0,
        amplitude_m: 0.0,
        period_s: 0.0,
        classification: 0,
        active: 0,
        _pad: 0,
    };
}

impl ClusterSlot {
    pub const EMPTY: Self = Self {
        cluster_id: 0,
        lat_deg: 0.0,
        lon_deg: 0.0,
        depth_km: 0.0,
        origin_time_s: 0.0,
        mag_default: 0.0,
        mag_low: 0.0,
        mag_ultralow: 0.0,
        num_picks: 0,
        residual_rms_s: 0.0,
        active: 0,
        _pad: 0,
    };
}

impl StationChannelState {
    pub const EMPTY: Self = Self {
        sta: 0.0,
        lta: 0.0,
        ratio: 0.0,
        gate_state: 0,
        pending_val: 0.0,
        last_sample: 0.0,
        prev_sample: 0.0,
        sample_rate_hz: 50.0,
        d1: 0.0,
        d2: 0.0,
        noise_var: 1.0,
        impulse_counter: 0,
    };
}

// Compile-time C-ABI layout & SRAM footprint verification (identical across 64-bit native & wasm32)
const _: () = {
    assert!(core::mem::size_of::<StationSlot>() == 20);
    assert!(core::mem::size_of::<PickSlot>() == 48);
    assert!(core::mem::size_of::<ClusterSlot>() == 56);
    assert!(core::mem::size_of::<StationChannelState>() == 48);
    assert!(core::mem::size_of::<HypocenterResult>() == 120);
    assert!(core::mem::align_of::<QuakeSnailArena>() == 64);
    assert!(core::mem::size_of::<QuakeSnailArena>() <= 2_097_152);
    assert!(core::mem::size_of::<QuakeSnailArena>().is_multiple_of(64));
    assert!(core::mem::size_of::<QuakeSnailArena>() == 1_758_016);
    assert!(core::mem::offset_of!(QuakeSnailArena, num_stations) == 5_120);
    assert!(core::mem::offset_of!(QuakeSnailArena, waveforms) == 5_128);
    assert!(core::mem::offset_of!(QuakeSnailArena, ring_heads) == 1_577_992);
    assert!(core::mem::offset_of!(QuakeSnailArena, num_picks) == 1_623_048);
    assert!(core::mem::offset_of!(QuakeSnailArena, num_clusters) == 1_623_952);
};

impl QuakeSnailArena {
    pub const fn new() -> Self {
        Self {
            stations: [StationSlot::EMPTY; MAX_STATIONS],
            num_stations: 0,
            waveforms: [0.0f32; MAX_STATIONS * NUM_BANDS * WAVEFORM_RING_CAPACITY],
            ring_heads: [0u64; MAX_STATIONS],
            channel_states: [[StationChannelState::EMPTY; NUM_BANDS]; MAX_STATIONS],
            picks: [PickSlot::EMPTY; MAX_PICKS],
            num_picks: 0,
            clusters: [ClusterSlot::EMPTY; MAX_CLUSTERS],
            num_clusters: 0,
            ray_nodes_xyz: [0.0f32; MAX_RAYS * RAY_DISCRETIZATION * 3],
            travel_times: [0.0f32; MAX_RAYS],
            ray_slowness: [0.0f32; MAX_RAYS * RAY_DISCRETIZATION],
            clock_mask: [0u8; MAX_STATIONS],
            nope_mask: [1u8; MAX_STATIONS],
            triad_tensor: [0.0f32; CASCADE_DIM * CASCADE_DIM * CASCADE_DIM],
            rotor_so6: [0.0f32; 36],
            scratch_buffer: [0u8; 65536],
        }
    }

    pub fn reset(&mut self) {
        self.num_stations = 0;
        self.num_picks = 0;
        self.num_clusters = 0;
        for s in 0..MAX_STATIONS {
            self.stations[s] = StationSlot::EMPTY;
            self.ring_heads[s] = 0;
            self.clock_mask[s] = 0;
            self.nope_mask[s] = 1;
            self.channel_states[s].fill(StationChannelState::EMPTY);
        }
        self.picks.fill(PickSlot::EMPTY);
        self.clusters.fill(ClusterSlot::EMPTY);
        self.travel_times.fill(0.0);
        self.triad_tensor.fill(0.0);
        self.rotor_so6.fill(0.0);
    }
}

impl Default for QuakeSnailArena {
    fn default() -> Self {
        Self::new()
    }
}

#[repr(C, align(64))]
struct SyncArena(UnsafeCell<QuakeSnailArena>);

// SAFETY: C-ABI callers serialize exclusive access to the process-global arena as documented
// on `quakesnail_arena_new` / `quakesnail_arena_free`.
unsafe impl Sync for SyncArena {}

static GLOBAL_ARENA: SyncArena = SyncArena(UnsafeCell::new(QuakeSnailArena::new()));

// --- Defensive FFI Pointer, Alignment, Bounds & Aliasing Guards ---

#[inline(always)]
fn is_aligned_non_null<T>(ptr: *const T) -> bool {
    !ptr.is_null() && ptr.is_aligned()
}

#[inline(always)]
fn checked_byte_len<T>(count: usize) -> Option<usize> {
    let bytes = count.checked_mul(core::mem::size_of::<T>())?;
    if bytes <= isize::MAX as usize {
        Some(bytes)
    } else {
        None
    }
}

#[inline(always)]
fn ranges_overlap(a_ptr: *const u8, a_len: usize, b_ptr: *const u8, b_len: usize) -> bool {
    if a_len == 0 || b_len == 0 {
        return false;
    }
    let a_start = a_ptr as usize;
    let b_start = b_ptr as usize;
    let a_end = match a_start.checked_add(a_len) {
        Some(end) => end,
        None => return true,
    };
    let b_end = match b_start.checked_add(b_len) {
        Some(end) => end,
        None => return true,
    };
    a_start < b_end && b_start < a_end
}

#[inline(always)]
unsafe fn arena_as_mut<'a>(arena: *mut QuakeSnailArena) -> Option<&'a mut QuakeSnailArena> {
    if !is_aligned_non_null(arena) {
        return None;
    }
    Some(&mut *arena)
}

// --- C-ABI Extern "C" Interface (12 exported symbols) ---

/// Returns a pointer to the static pre-allocated 64-byte aligned `QuakeSnailArena` (< 2.0 MB SRAM)
/// with 0 dynamic heap allocations.
///
/// # Safety
/// Caller must ensure exclusive access while mutating the global static arena and may pass the
/// returned pointer to `quakesnail_arena_free` when finished.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_arena_new() -> *mut QuakeSnailArena {
    let ptr = GLOBAL_ARENA.0.get();
    (*ptr).reset();
    ptr
}

/// Resets a `QuakeSnailArena` instance previously obtained from `quakesnail_arena_new`.
///
/// # Safety
/// If non-null, `arena` must be a valid pointer obtained from `quakesnail_arena_new`.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_arena_free(arena: *mut QuakeSnailArena) {
    if !arena.is_null() && arena == GLOBAL_ARENA.0.get() {
        (*arena).reset();
    }
}

/// Resets the internal state and counters of a `QuakeSnailArena`.
///
/// # Safety
/// `arena` must be a valid, 64-byte aligned, non-null pointer to an initialized `QuakeSnailArena`.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_arena_reset(arena: *mut QuakeSnailArena) {
    if let Some(a) = arena_as_mut(arena) {
        a.reset();
    }
}

/// Returns the total byte size of `QuakeSnailArena`.
///
/// # Safety
/// This function does not dereference any pointers and is safe to call from any caller.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_get_arena_size_bytes() -> usize {
    core::mem::size_of::<QuakeSnailArena>()
}

/// Registers a new seismic station slot in the arena.
///
/// # Safety
/// `arena` must be a valid, 64-byte aligned, non-null pointer to an initialized `QuakeSnailArena`.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_register_station(
    arena: *mut QuakeSnailArena,
    station_id: i32,
    lat_deg: f32,
    lon_deg: f32,
    alt_m: f32,
) -> i32 {
    let a = match arena_as_mut(arena) {
        Some(ptr) => ptr,
        None => return -1,
    };
    safe_core::register_station(a, station_id, lat_deg, lon_deg, alt_m)
}

/// Pushes a single raw sample to the station ring buffer and updates channel state.
///
/// # Safety
/// `arena` must be a valid, 64-byte aligned, non-null pointer to an initialized `QuakeSnailArena`.
/// `out_pick`, if non-null, must point to valid, aligned, writable memory for a `PickSlot`
/// that does not overlap `arena`.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_push_sample(
    arena: *mut QuakeSnailArena,
    station_idx: i32,
    raw_sample: f32,
    dt: f32,
    out_pick: *mut PickSlot,
) -> i32 {
    if !is_aligned_non_null(arena) {
        return -1;
    }
    if !out_pick.is_null()
        && (!is_aligned_non_null(out_pick)
            || ranges_overlap(
                arena as *const u8,
                core::mem::size_of::<QuakeSnailArena>(),
                out_pick as *const u8,
                core::mem::size_of::<PickSlot>(),
            ))
    {
        return -1;
    }
    let a = &mut *arena;
    let out_opt = if out_pick.is_null() {
        None
    } else {
        Some(&mut *out_pick)
    };
    safe_core::push_sample(a, station_idx, raw_sample, dt, out_opt)
}

/// Processes a slice of waveform samples for a given station and band.
///
/// # Safety
/// `arena` must be a valid, 64-byte aligned, non-null pointer to an initialized `QuakeSnailArena`.
/// `samples` must point to an aligned array of at least `count` readable contiguous `f32` elements
/// that does not overlap `arena`.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_process_station_waveform(
    arena: *mut QuakeSnailArena,
    station_idx: usize,
    band_idx: usize,
    samples: *const f32,
    count: usize,
) -> i32 {
    if !is_aligned_non_null(arena) {
        return -1;
    }
    if station_idx >= MAX_STATIONS || band_idx >= NUM_BANDS {
        return -2;
    }
    if count == 0 {
        let a = &mut *arena;
        if station_idx >= a.num_stations as usize {
            return -2;
        }
        return CLASSIFICATION_NOMINAL;
    }
    let sample_bytes = match checked_byte_len::<f32>(count) {
        Some(bytes) => bytes,
        None => return -2,
    };
    if !is_aligned_non_null(samples)
        || ranges_overlap(
            arena as *const u8,
            core::mem::size_of::<QuakeSnailArena>(),
            samples as *const u8,
            sample_bytes,
        )
    {
        return -2;
    }

    let a = &mut *arena;
    let input_slice = core::slice::from_raw_parts(samples, count);
    safe_core::process_station_waveform(a, station_idx, band_idx, input_slice)
}

/// Processes a contiguous batch of raw waveform samples for one station across all 3 filter bands,
/// Beltrami/Morse impulse gating, 1-sample causal deferral, and periodic microseism quarantine.
///
/// Stamps emitted `PickSlot`s with exact arrival timestamps (`start_time_s + i * dt`) and writes
/// up to `max_out_picks` into `out_picks`, storing the total emitted count in `*out_num_picks`.
///
/// # Safety
/// `arena` must be a valid 64-byte aligned pointer to an initialized `QuakeSnailArena`.
/// When `count > 0`, `samples` must point to `count` aligned readable `f32` elements disjoint from `arena`.
/// When `out_picks` is non-null and `max_out_picks > 0`, it must point to `max_out_picks` writable aligned `PickSlot`s
/// disjoint from `arena` and `samples`. When `out_num_picks` is non-null, it must be aligned and disjoint.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn quakesnail_push_samples_batch(
    arena: *mut QuakeSnailArena,
    station_idx: i32,
    samples: *const f32,
    count: usize,
    start_time_s: f64,
    dt: f32,
    out_picks: *mut PickSlot,
    max_out_picks: usize,
    out_num_picks: *mut u32,
) -> i32 {
    if !is_aligned_non_null(arena) {
        return -1;
    }
    if station_idx < 0 || (station_idx as usize) >= MAX_STATIONS {
        return -2;
    }
    let arena_bytes = core::mem::size_of::<QuakeSnailArena>();
    if !out_num_picks.is_null()
        && (!is_aligned_non_null(out_num_picks)
            || ranges_overlap(
                arena as *const u8,
                arena_bytes,
                out_num_picks as *const u8,
                core::mem::size_of::<u32>(),
            ))
    {
        return -1;
    }
    if !out_picks.is_null() && max_out_picks > 0 {
        let Some(picks_bytes) = checked_byte_len::<PickSlot>(max_out_picks) else {
            return -2;
        };
        if !is_aligned_non_null(out_picks)
            || ranges_overlap(
                arena as *const u8,
                arena_bytes,
                out_picks as *const u8,
                picks_bytes,
            )
            || (!out_num_picks.is_null()
                && ranges_overlap(
                    out_picks as *const u8,
                    picks_bytes,
                    out_num_picks as *const u8,
                    core::mem::size_of::<u32>(),
                ))
        {
            return -1;
        }
    }
    if count == 0 {
        let a = &mut *arena;
        if (station_idx as usize) >= a.num_stations as usize {
            return -2;
        }
        if !out_num_picks.is_null() {
            *out_num_picks = 0;
        }
        return CLASSIFICATION_NOMINAL;
    }
    let Some(sample_bytes) = checked_byte_len::<f32>(count) else {
        return -2;
    };
    if !is_aligned_non_null(samples)
        || ranges_overlap(
            arena as *const u8,
            arena_bytes,
            samples as *const u8,
            sample_bytes,
        )
        || (!out_picks.is_null()
            && max_out_picks > 0
            && ranges_overlap(
                samples as *const u8,
                sample_bytes,
                out_picks as *const u8,
                max_out_picks * core::mem::size_of::<PickSlot>(),
            ))
        || (!out_num_picks.is_null()
            && ranges_overlap(
                samples as *const u8,
                sample_bytes,
                out_num_picks as *const u8,
                core::mem::size_of::<u32>(),
            ))
    {
        return -2;
    }

    let a = &mut *arena;
    let input_slice = core::slice::from_raw_parts(samples, count);
    let picks_out_slice = if out_picks.is_null() || max_out_picks == 0 {
        &mut [][..]
    } else {
        core::slice::from_raw_parts_mut(out_picks, max_out_picks)
    };
    let (last_class, n_emitted) =
        safe_core::push_samples_batch(a, station_idx, input_slice, start_time_s, dt, picks_out_slice);
    if !out_num_picks.is_null() {
        *out_num_picks = n_emitted;
    }
    last_class
}

/// Associates recorded phase picks into event clusters.
///
/// # Safety
/// `arena` must be a valid, 64-byte aligned, non-null pointer to an initialized `QuakeSnailArena`.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_associate_phases(
    arena: *mut QuakeSnailArena,
    max_clusters: usize,
) -> i32 {
    let a = match arena_as_mut(arena) {
        Some(ptr) => ptr,
        None => return -1,
    };
    safe_core::associate_phases(a, max_clusters)
}

/// Associates phase wavefronts using an optional custom cascade tensor.
///
/// # Safety
/// `arena` must be a valid, 64-byte aligned, non-null pointer to an initialized `QuakeSnailArena`.
/// If non-null, `w_rec` must point to `CASCADE_DIM^3` contiguous aligned readable `f32` elements
/// disjoint from `arena` and `out_cluster`.
/// If non-null, `out_cluster` must point to valid aligned writable memory for a `ClusterSlot`
/// disjoint from `arena` and `w_rec`.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_associate_wavefronts(
    arena: *mut QuakeSnailArena,
    w_rec: *const f32,
    out_cluster: *mut ClusterSlot,
) -> i32 {
    if !is_aligned_non_null(arena) {
        return -1;
    }
    let arena_bytes = core::mem::size_of::<QuakeSnailArena>();
    let w_bytes = W_REC_LEN * core::mem::size_of::<f32>();
    let cluster_bytes = core::mem::size_of::<ClusterSlot>();

    if !out_cluster.is_null()
        && (!is_aligned_non_null(out_cluster)
            || ranges_overlap(
                arena as *const u8,
                arena_bytes,
                out_cluster as *const u8,
                cluster_bytes,
            ))
    {
        return -1;
    }
    if !w_rec.is_null()
        && (!is_aligned_non_null(w_rec)
            || ranges_overlap(arena as *const u8, arena_bytes, w_rec as *const u8, w_bytes)
            || (!out_cluster.is_null()
                && ranges_overlap(
                    w_rec as *const u8,
                    w_bytes,
                    out_cluster as *const u8,
                    cluster_bytes,
                )))
    {
        return -1;
    }

    let a = &mut *arena;
    let w_opt = if w_rec.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(w_rec, W_REC_LEN))
    };
    let out_opt = if out_cluster.is_null() {
        None
    } else {
        Some(&mut *out_cluster)
    };
    safe_core::associate_wavefronts(a, w_opt, out_opt)
}

/// Inverts the hypocenter for the specified cluster.
///
/// # Safety
/// `arena` must be a valid, 64-byte aligned, non-null pointer to an initialized `QuakeSnailArena`.
/// `out_hypo` must point to valid aligned writable memory for a `HypocenterResult`
/// disjoint from `arena`.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_invert_hypocenter(
    arena: *mut QuakeSnailArena,
    cluster_idx: usize,
    out_hypo: *mut HypocenterResult,
) -> i32 {
    if !is_aligned_non_null(arena) {
        return -1;
    }
    if !is_aligned_non_null(out_hypo)
        || ranges_overlap(
            arena as *const u8,
            core::mem::size_of::<QuakeSnailArena>(),
            out_hypo as *const u8,
            core::mem::size_of::<HypocenterResult>(),
        )
    {
        return -2;
    }
    let a = &*arena;
    safe_core::invert_hypocenter(a, cluster_idx, &mut *out_hypo)
}

/// Inverts the hypocenter using damped Huber-IRLS.
///
/// # Safety
/// `arena` must be a valid, 64-byte aligned, non-null pointer to an initialized `QuakeSnailArena`.
/// If non-null, `out_lat_lon_depth_time` must point to at least 4 aligned writable `f32` elements
/// disjoint from `arena` and `out_covariance_3x3`.
/// If non-null, `out_covariance_3x3` must point to at least 9 aligned writable `f32` elements
/// disjoint from `arena` and `out_lat_lon_depth_time`.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_invert_hypocenter_huber(
    arena: *mut QuakeSnailArena,
    cluster_idx: i32,
    lambda_ridge: f32,
    max_iter: i32,
    out_lat_lon_depth_time: *mut f32,
    out_covariance_3x3: *mut f32,
) -> i32 {
    if !is_aligned_non_null(arena) {
        return -1;
    }
    let arena_bytes = core::mem::size_of::<QuakeSnailArena>();
    let params_bytes = 4 * core::mem::size_of::<f32>();
    let cov_bytes = 9 * core::mem::size_of::<f32>();

    if !out_lat_lon_depth_time.is_null()
        && (!is_aligned_non_null(out_lat_lon_depth_time)
            || ranges_overlap(
                arena as *const u8,
                arena_bytes,
                out_lat_lon_depth_time as *const u8,
                params_bytes,
            ))
    {
        return -1;
    }
    if !out_covariance_3x3.is_null()
        && (!is_aligned_non_null(out_covariance_3x3)
            || ranges_overlap(
                arena as *const u8,
                arena_bytes,
                out_covariance_3x3 as *const u8,
                cov_bytes,
            )
            || (!out_lat_lon_depth_time.is_null()
                && ranges_overlap(
                    out_lat_lon_depth_time as *const u8,
                    params_bytes,
                    out_covariance_3x3 as *const u8,
                    cov_bytes,
                )))
    {
        return -1;
    }

    let a = &*arena;
    let out_params = if out_lat_lon_depth_time.is_null() {
        None
    } else {
        Some(&mut *(out_lat_lon_depth_time as *mut [f32; 4]))
    };
    let out_cov = if out_covariance_3x3.is_null() {
        None
    } else {
        Some(&mut *(out_covariance_3x3 as *mut [f32; 9]))
    };
    safe_core::invert_hypocenter_huber(a, cluster_idx, lambda_ridge, max_iter, out_params, out_cov)
}

/// Computes 3D pseudo-bending raytracing across 1D PREM + slab.
///
/// # Safety
/// `src_xyz` and `rcv_xyz` must each point to at least 3 aligned readable `f32` elements.
/// `out_travel_time` must point to a valid aligned writable `f32` disjoint from inputs and `out_ray_xyz`.
/// If non-null, `out_ray_xyz` must point to at least `num_nodes.clamp(8, RAY_DISCRETIZATION) * 3`
/// aligned writable `f32` elements disjoint from inputs and `out_travel_time`.
#[no_mangle]
pub unsafe extern "C" fn quakesnail_raytrace_prem_slab(
    src_xyz: *const f32,
    rcv_xyz: *const f32,
    phase: i32,
    slab_dip_deg: f32,
    slab_azimuth_deg: f32,
    out_ray_xyz: *mut f32,
    num_nodes: i32,
    out_travel_time: *mut f32,
) -> i32 {
    if !is_aligned_non_null(src_xyz)
        || !is_aligned_non_null(rcv_xyz)
        || !is_aligned_non_null(out_travel_time)
    {
        return -1;
    }
    if !out_ray_xyz.is_null() && !is_aligned_non_null(out_ray_xyz) {
        return -1;
    }
    if !slab_dip_deg.is_finite() || !slab_azimuth_deg.is_finite() || num_nodes <= 0 {
        return -2;
    }

    let n = num_nodes.clamp(8, RAY_DISCRETIZATION as i32) as usize;
    let xyz3_bytes = 3 * core::mem::size_of::<f32>();
    let tt_bytes = core::mem::size_of::<f32>();
    let ray_bytes = n * 3 * core::mem::size_of::<f32>();

    if ranges_overlap(out_travel_time as *const u8, tt_bytes, src_xyz as *const u8, xyz3_bytes)
        || ranges_overlap(out_travel_time as *const u8, tt_bytes, rcv_xyz as *const u8, xyz3_bytes)
    {
        return -1;
    }
    if !out_ray_xyz.is_null()
        && (ranges_overlap(out_ray_xyz as *const u8, ray_bytes, src_xyz as *const u8, xyz3_bytes)
            || ranges_overlap(out_ray_xyz as *const u8, ray_bytes, rcv_xyz as *const u8, xyz3_bytes)
            || ranges_overlap(
                out_ray_xyz as *const u8,
                ray_bytes,
                out_travel_time as *const u8,
                tt_bytes,
            ))
    {
        return -1;
    }

    let src_slice = core::slice::from_raw_parts(src_xyz, 3);
    let rcv_slice = core::slice::from_raw_parts(rcv_xyz, 3);
    let src_arr = [src_slice[0], src_slice[1], src_slice[2]];
    let rcv_arr = [rcv_slice[0], rcv_slice[1], rcv_slice[2]];

    let out_ray = if out_ray_xyz.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(out_ray_xyz, n * 3))
    };
    safe_core::raytrace_prem_slab(
        &src_arr,
        &rcv_arr,
        phase,
        slab_dip_deg,
        slab_azimuth_deg,
        out_ray,
        num_nodes,
        &mut *out_travel_time,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arena_size_under_2mb() {
        let size = core::mem::size_of::<QuakeSnailArena>();
        std::println!(
            "QuakeSnailArena size: {} bytes ({:.2} MB)",
            size,
            size as f64 / (1024.0 * 1024.0)
        );
        assert!(
            size <= 2_097_152,
            "QuakeSnailArena exceeded 2.0 MB SRAM limit: {}",
            size
        );
    }

    #[test]
    fn test_bandpass_biquad_filtering() {
        let coeffs = filter::BiquadCoeffs::bandpass(2.0, 5.0, 50.0);
        let mut d1 = 0.0f32;
        let mut d2 = 0.0f32;

        // Feed impulse: 1.0, then zeros
        let y0 = coeffs.step(1.0, &mut d1, &mut d2);
        let y1 = coeffs.step(0.0, &mut d1, &mut d2);
        let y2 = coeffs.step(0.0, &mut d1, &mut d2);

        assert!(y0.is_finite());
        assert!(y1.is_finite());
        assert!(y2.is_finite());
        assert!(y0.abs() > 0.0);
    }

    #[test]
    fn test_1_sample_causal_deferral_glint_rejection() {
        let coeffs = filter::BiquadCoeffs::bandpass(2.0, 5.0, 50.0);
        let mut state = StationChannelState {
            sample_rate_hz: 50.0,
            noise_var: 1.0,
            ..StationChannelState::default()
        };

        // Prime filter with 100 nominal samples
        for _ in 0..100 {
            let ev = filter::process_channel_sample(0.01, &coeffs, &mut state, false);
            assert_eq!(ev.classification, CLASSIFICATION_NOMINAL);
        }

        // Send a single-sample isolated packet spike (telemetry glitch)
        let ev_spike = filter::process_channel_sample(100.0, &coeffs, &mut state, false);
        assert_eq!(ev_spike.classification, CLASSIFICATION_PENDING_IMPULSE);

        // Next sample t+1 drops back down to baseline
        let ev_next = filter::process_channel_sample(0.01, &coeffs, &mut state, false);
        assert_eq!(ev_next.classification, CLASSIFICATION_GLINT_REJECTED);
    }

    #[test]
    fn test_1_sample_causal_deferral_p_wave_onset() {
        let coeffs = filter::BiquadCoeffs::bandpass(2.0, 5.0, 50.0);
        let mut state = StationChannelState {
            sample_rate_hz: 50.0,
            noise_var: 1.0,
            ..StationChannelState::default()
        };

        for _ in 0..100 {
            filter::process_channel_sample(0.01, &coeffs, &mut state, false);
        }

        // Send high onset that sustains energy (genuine P-wave arrival)
        let ev1 = filter::process_channel_sample(10.0, &coeffs, &mut state, false);
        assert_eq!(ev1.classification, CLASSIFICATION_PENDING_IMPULSE);

        let ev2 = filter::process_channel_sample(12.0, &coeffs, &mut state, false);
        assert_eq!(ev2.classification, CLASSIFICATION_P_WAVE_ONSET);
    }

    #[test]
    fn test_so_c_triad_orthogonality() {
        let mut w = [0.0f32; CASCADE_DIM * CASCADE_DIM * CASCADE_DIM];
        for i in 0..CASCADE_DIM {
            for j in 0..CASCADE_DIM {
                for k in 0..CASCADE_DIM {
                    w[i * CASCADE_DIM * CASCADE_DIM + j * CASCADE_DIM + k] =
                        ((i + 1) * (j + 2) * (k + 3)) as f32 * 0.01;
                }
            }
        }

        let u = [0.5f32, -0.2, 0.8, 0.1, -0.4, 0.3, 0.0, -0.1];
        let v = [0.1f32, 0.4, -0.5, 0.2, 0.7, -0.3, 0.6, 0.1];
        let mut bw = [0.0f32; CASCADE_DIM];

        associate::evaluate_so_c_triad(&w, &u, &v, &mut bw);

        let mut dot = 0.0f32;
        for k in 0..CASCADE_DIM {
            dot += v[k] * bw[k];
        }
        std::println!("<v, B_W(u, v)> = {:.2e}", dot);
        assert!(
            dot.abs() < 1e-6,
            "so(C) triad tangent orthogonality violated: {}",
            dot
        );
    }

    #[test]
    fn test_so6_kelvin_mandel_orthogonality_and_trace() {
        let theta = 30.0f32.to_radians();
        let cos_t = fast_cos(theta);
        let sin_t = fast_sin(theta);
        let r_so3 = [cos_t, -sin_t, 0.0, sin_t, cos_t, 0.0, 0.0, 0.0, 1.0];

        let mut rotor = [0.0f32; 36];
        invert::compute_so6_kelvin_mandel_rotor(&r_so3, &mut rotor);

        for r in 0..6 {
            for c in 0..6 {
                let mut dot = 0.0f32;
                for k in 0..6 {
                    dot += rotor[k * 6 + r] * rotor[k * 6 + c];
                }
                let expected = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (dot - expected).abs() < 1e-5,
                    "M^T M != I at ({}, {}): {}",
                    r,
                    c,
                    dot
                );
            }
        }
    }

    #[test]
    fn test_prem_and_pseudo_bending_raytrace() {
        let (vp0, vs0) = (invert::prem_vp_kms(6371.0), invert::prem_vs_kms(6371.0));
        assert!((vp0 - 5.8).abs() < 0.1);
        assert!((vs0 - 3.2).abs() < 0.1);

        let mut nodes = [0.0f32; RAY_DISCRETIZATION * 3];
        let mut travel_time = 0.0f32;
        invert::trace_pseudo_bending_prem_slab(
            35.0,
            139.0,
            30.0,
            36.0,
            140.0,
            0.0,
            0,
            45.0,
            90.0,
            16,
            &mut nodes[..16 * 3],
            &mut travel_time,
        );
        std::println!("Ray travel time: {:.3} s", travel_time);
        assert!(travel_time > 10.0 && travel_time < 50.0);
    }

    #[test]
    fn test_struct_layout_and_alignment_invariants() {
        assert_eq!(core::mem::align_of::<QuakeSnailArena>(), 64);
        assert_eq!(core::mem::size_of::<StationSlot>(), 20);
        assert_eq!(core::mem::size_of::<PickSlot>(), 48);
        assert_eq!(core::mem::size_of::<ClusterSlot>(), 56);
        assert_eq!(core::mem::size_of::<StationChannelState>(), 48);
        assert_eq!(core::mem::size_of::<HypocenterResult>(), 120);
        assert_eq!(core::mem::size_of::<QuakeSnailArena>() % 64, 0);
        assert_eq!(core::mem::size_of::<QuakeSnailArena>(), 1_758_016);
    }

    #[test]
    fn test_push_samples_batch_parity_with_push_sample() {
        let mut samples = [0.01f32; 160];
        // Isolated 1-sample glitch at index 110 (must be rejected)
        samples[110] = 100.0;
        // Genuine sustained P-wave onset starting at index 130
        for s in &mut samples[130..150] {
            *s = 12.0;
        }

        let alloc_arena = || -> std::boxed::Box<QuakeSnailArena> {
            let layout = core::alloc::Layout::new::<QuakeSnailArena>();
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) as *mut QuakeSnailArena };
            assert!(!ptr.is_null());
            let mut b = unsafe { std::boxed::Box::from_raw(ptr) };
            b.reset();
            b
        };
        let mut arena_single = alloc_arena();
        let mut arena_batch = alloc_arena();
        let s1 = safe_core::register_station(&mut arena_single, 1, 35.0, 139.0, 0.0);
        let s2 = safe_core::register_station(&mut arena_batch, 1, 35.0, 139.0, 0.0);
        assert_eq!(s1, 0);
        assert_eq!(s2, 0);

        let mut single_picks: std::vec::Vec<PickSlot> = std::vec::Vec::new();
        let mut last_single = CLASSIFICATION_NOMINAL;
        for (i, &val) in samples.iter().enumerate() {
            let mut p = PickSlot::EMPTY;
            last_single = safe_core::push_sample(&mut arena_single, 0, val, 0.02, Some(&mut p));
            if p.active != 0 {
                p.arrival_time_s = 100.0 + (i as f64) * (0.02f32 as f64);
                single_picks.push(p);
            }
        }

        let mut batch_picks_buf = [PickSlot::EMPTY; 32];
        let (last_batch, n_batch) = safe_core::push_samples_batch(
            &mut arena_batch,
            0,
            &samples,
            100.0,
            0.02,
            &mut batch_picks_buf,
        );

        assert_eq!(last_batch, last_single);
        assert_eq!(n_batch as usize, single_picks.len());
        assert!(n_batch >= 1, "Expected genuine P-wave onset pick in batch");
        assert_eq!(arena_batch.ring_heads[0], arena_single.ring_heads[0]);
        assert_eq!(arena_batch.channel_states[0], arena_single.channel_states[0]);
        for k in 0..(n_batch as usize) {
            assert_eq!(batch_picks_buf[k].snr, single_picks[k].snr);
            assert_eq!(batch_picks_buf[k].amplitude_m, single_picks[k].amplitude_m);
            assert!((batch_picks_buf[k].arrival_time_s - single_picks[k].arrival_time_s).abs() < 1e-9);
        }
    }

    #[test]
    fn test_ffi_null_nan_and_bounds_guards() {
        unsafe {
            assert_eq!(
                quakesnail_register_station(core::ptr::null_mut(), 1, 35.0, 139.0, 0.0),
                -1
            );
            let arena = quakesnail_arena_new();
            assert!(!arena.is_null());
            assert_eq!((arena as usize) % 64, 0);
            assert_eq!(
                quakesnail_register_station(arena, 1, f32::NAN, 139.0, 0.0),
                -3
            );
            assert_eq!(
                quakesnail_register_station(arena, 1, 35.0, f32::INFINITY, 0.0),
                -3
            );
            assert_eq!(
                quakesnail_push_sample(arena, -1, 0.1, 0.02, core::ptr::null_mut()),
                -2
            );
            assert_eq!(
                quakesnail_raytrace_prem_slab(
                    core::ptr::null(),
                    core::ptr::null(),
                    0,
                    45.0,
                    90.0,
                    core::ptr::null_mut(),
                    16,
                    core::ptr::null_mut()
                ),
                -1
            );
            let bad_src = [f32::NAN, 139.0, 30.0];
            let ok_rcv = [36.0, 140.0, 0.0];
            let mut tt = 0.0f32;
            assert_eq!(
                quakesnail_raytrace_prem_slab(
                    bad_src.as_ptr(),
                    ok_rcv.as_ptr(),
                    0,
                    45.0,
                    90.0,
                    core::ptr::null_mut(),
                    16,
                    &mut tt
                ),
                -2
            );
            quakesnail_arena_free(arena);
        }
    }

    #[test]
    fn test_simd_dot_and_transcendental_precision() {
        let a: [f32; 19] = core::array::from_fn(|i| (i as f32) * 0.25 - 2.0);
        let b: [f32; 19] = core::array::from_fn(|i| ((i as f32) * 0.37).sin());
        let expected: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let got = math::dot_f32(&a, &b);
        assert!(
            (got - expected).abs() < 1e-5,
            "dot_f32 mismatch: got={got}, expected={expected}"
        );

        for &x in &[-10.0f32, -1.5, -0.01, 0.0, 0.01, 1.5, 10.0] {
            let rel = (math::fast_exp(x) - x.exp()).abs() / x.exp().max(1e-30);
            assert!(rel < 1e-5, "fast_exp({x}) rel err = {rel}");
        }
        for &x in &[1e-6f32, 0.25, 1.0, core::f32::consts::E, 100.0, 1e6] {
            let err = (math::fast_ln(x) - x.ln()).abs();
            assert!(err < 1e-5, "fast_ln({x}) err = {err}");
        }
        for &x in &[-3.0f32, -1.0, 0.0, 0.7, 2.5, 6.0] {
            assert!((math::fast_sin(x) - x.sin()).abs() < 1e-5);
            assert!((math::fast_cos(x) - x.cos()).abs() < 1e-5);
        }
    }
}
