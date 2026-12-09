/**
 * @file quakesnail.h
 * @brief Unified ANSI C99/C11/C++17 C-ABI Header for sneed-and-feed/quakesnail.
 *
 * Exposes all 13 allocation-free #![no_std] Rust Quad-SIMD seismic engine
 * symbols, fixed 64-byte aligned QuakeSnailArena geometry (< 2.0 MB SRAM),
 * multi-band biquad & 3-point discrete Morse impulse gating, so(C) triad
 * phase association, 3D PREM+slab pseudo-bending raytracing, and damped
 * Huber-IRLS hypocenter inversion.
 *
 * License: CC0-1.0 (Public Domain)
 */

#ifndef QUAKESNAIL_H
#define QUAKESNAIL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 64-byte cache-line alignment macros for C11, C++11, MSVC, GCC, and Clang */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define QUAKESNAIL_ALIGN64 alignas(64)
  #define QUAKESNAIL_STRUCT_ALIGN64 alignas(64)
  #define QUAKESNAIL_MEMBER_ALIGN64
#elif defined(_MSC_VER)
  #define QUAKESNAIL_ALIGN64 __declspec(align(64))
  #define QUAKESNAIL_STRUCT_ALIGN64 __declspec(align(64))
  #define QUAKESNAIL_MEMBER_ALIGN64
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define QUAKESNAIL_ALIGN64 _Alignas(64)
  #if defined(__GNUC__) || defined(__clang__)
    #define QUAKESNAIL_STRUCT_ALIGN64 __attribute__((aligned(64)))
    #define QUAKESNAIL_MEMBER_ALIGN64
  #else
    #define QUAKESNAIL_STRUCT_ALIGN64
    #define QUAKESNAIL_MEMBER_ALIGN64 _Alignas(64)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define QUAKESNAIL_ALIGN64 __attribute__((aligned(64)))
  #define QUAKESNAIL_STRUCT_ALIGN64 __attribute__((aligned(64)))
  #define QUAKESNAIL_MEMBER_ALIGN64
#else
  #define QUAKESNAIL_ALIGN64
  #define QUAKESNAIL_STRUCT_ALIGN64
  #define QUAKESNAIL_MEMBER_ALIGN64
#endif

/* Compile-time static assertion helper for C11, C++11, and C99 fallback */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define QUAKESNAIL_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define QUAKESNAIL_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
  #define QUAKESNAIL_STATIC_ASSERT_JOIN2(a, b) a##b
  #define QUAKESNAIL_STATIC_ASSERT_JOIN(a, b) QUAKESNAIL_STATIC_ASSERT_JOIN2(a, b)
  #define QUAKESNAIL_STATIC_ASSERT(cond, msg) \
      typedef char QUAKESNAIL_STATIC_ASSERT_JOIN(quakesnail_static_assert_line_, __LINE__)[(cond) ? 1 : -1]
#endif

/* ========================================================================= */
/* Arena Geometry, Phase & Classification Constants                          */
/* ========================================================================= */

#define QUAKESNAIL_MAX_STATIONS 256
#define QUAKESNAIL_WAVEFORM_RING_CAPACITY 512
#define QUAKESNAIL_NUM_BANDS 3
#define QUAKESNAIL_MAX_PICKS 128
#define QUAKESNAIL_MAX_CLUSTERS 16
#define QUAKESNAIL_MAX_RAYS 64
#define QUAKESNAIL_RAY_DISCRETIZATION 64
#define QUAKESNAIL_CASCADE_DIM 8
#define QUAKESNAIL_SCRATCH_BUFFER_BYTES 65536
#define QUAKESNAIL_ARENA_MAX_BYTES 2097152
#define QUAKESNAIL_ARENA_SIZE_BYTES 1758016
#define QUAKESNAIL_ARENA_SIZE_BYTES_64 QUAKESNAIL_ARENA_SIZE_BYTES

/* 1-Sample Causal Deferral & Morse Gate Classification Codes */
#define QUAKESNAIL_CLASSIFICATION_NOMINAL 0
#define QUAKESNAIL_CLASSIFICATION_PENDING_IMPULSE 1
#define QUAKESNAIL_CLASSIFICATION_P_WAVE_ONSET 2
#define QUAKESNAIL_CLASSIFICATION_GLINT_REJECTED 3
#define QUAKESNAIL_CLASSIFICATION_STEP_MANEUVER 4

/* Seismic Phase Codes */
#define QUAKESNAIL_PHASE_P 0
#define QUAKESNAIL_PHASE_S 1
#define QUAKESNAIL_PHASE_PKP 2
#define QUAKESNAIL_PHASE_PKIKP 3
#define QUAKESNAIL_PHASE_PMP 4
#define QUAKESNAIL_PHASE_PCP 5

/* ========================================================================= */
/* C-ABI Data Structures                                                     */
/* ========================================================================= */

/** Registered seismic station slot (20 bytes). */
typedef struct StationSlot {
    int32_t station_id;
    float lat_deg;
    float lon_deg;
    float alt_m;
    int32_t active;
} StationSlot;

/** Detected seismic phase pick slot (48 bytes). */
typedef struct PickSlot {
    int32_t pick_id;
    int32_t station_idx;
    int32_t phase_type;      /* QUAKESNAIL_PHASE_* */
    double arrival_time_s;
    float snr;
    float amplitude_m;
    float period_s;
    int32_t classification;  /* QUAKESNAIL_CLASSIFICATION_* */
    int32_t active;
    int32_t _pad;
} PickSlot;

/** Associated earthquake event cluster slot (56 bytes). */
typedef struct ClusterSlot {
    int32_t cluster_id;
    float lat_deg;
    float lon_deg;
    float depth_km;
    double origin_time_s;
    float mag_default;
    float mag_low;
    float mag_ultralow;
    int32_t num_picks;
    float residual_rms_s;
    int32_t active;
    int32_t _pad;
} ClusterSlot;

/** Per-station, per-band recursive biquad + STA/LTA + Morse gate state (48 bytes). */
typedef struct StationChannelState {
    float sta;
    float lta;
    float ratio;
    int32_t gate_state;
    float pending_val;
    float last_sample;
    float prev_sample;
    float sample_rate_hz;
    float d1;
    float d2;
    float noise_var;
    int32_t impulse_counter;
} StationChannelState;

/** Damped Huber-IRLS 3D hypocenter inversion result with 4x4 covariance (120 bytes). */
typedef struct HypocenterResult {
    float lat_deg;
    float lon_deg;
    float depth_km;
    double origin_time_s;
    float mag_default;
    float mag_low;
    float mag_ultralow;
    float semi_major_km;
    float semi_minor_km;
    float depth_error_km;
    float residual_rms_s;
    int32_t num_picks;
    float cov_matrix[16]; /* 4x4 row-major parameter covariance matrix */
} HypocenterResult;

/**
 * Static Pre-Allocated Seismic Arena (< 2.0 MB fixed SRAM, 0 heap allocations).
 * 64-byte cache-line aligned for Broadcom BCM2712 Cortex-A76 / x86_64 AVX2 / NEON / WASM32.
 * Uses explicit fixed-width uint64_t counters/indices for exact 32-bit WASM32 / 64-bit ABI parity:
 * 1,758,016 bytes (27,469 64-byte cache lines).
 */
typedef struct QUAKESNAIL_STRUCT_ALIGN64 QuakeSnailArena {
    QUAKESNAIL_MEMBER_ALIGN64 StationSlot stations[QUAKESNAIL_MAX_STATIONS];
    uint64_t num_stations;

    float waveforms[QUAKESNAIL_MAX_STATIONS * QUAKESNAIL_NUM_BANDS * QUAKESNAIL_WAVEFORM_RING_CAPACITY];
    uint64_t ring_heads[QUAKESNAIL_MAX_STATIONS];

    StationChannelState channel_states[QUAKESNAIL_MAX_STATIONS][QUAKESNAIL_NUM_BANDS];

    PickSlot picks[QUAKESNAIL_MAX_PICKS];
    uint64_t num_picks;

    ClusterSlot clusters[QUAKESNAIL_MAX_CLUSTERS];
    uint64_t num_clusters;

    float ray_nodes_xyz[QUAKESNAIL_MAX_RAYS * QUAKESNAIL_RAY_DISCRETIZATION * 3];
    float travel_times[QUAKESNAIL_MAX_RAYS];
    float ray_slowness[QUAKESNAIL_MAX_RAYS * QUAKESNAIL_RAY_DISCRETIZATION];

    uint8_t clock_mask[QUAKESNAIL_MAX_STATIONS];
    uint8_t nope_mask[QUAKESNAIL_MAX_STATIONS];

    float triad_tensor[QUAKESNAIL_CASCADE_DIM * QUAKESNAIL_CASCADE_DIM * QUAKESNAIL_CASCADE_DIM];
    float rotor_so6[36];

    uint8_t scratch_buffer[QUAKESNAIL_SCRATCH_BUFFER_BYTES];
} QuakeSnailArena;

QUAKESNAIL_STATIC_ASSERT(sizeof(StationSlot) == 20, "StationSlot size must be 20 bytes");
QUAKESNAIL_STATIC_ASSERT(sizeof(PickSlot) == 48, "PickSlot size must be 48 bytes");
QUAKESNAIL_STATIC_ASSERT(sizeof(ClusterSlot) == 56, "ClusterSlot size must be 56 bytes");
QUAKESNAIL_STATIC_ASSERT(sizeof(StationChannelState) == 48, "StationChannelState size must be 48 bytes");
QUAKESNAIL_STATIC_ASSERT(sizeof(HypocenterResult) == 120, "HypocenterResult size must be 120 bytes");
QUAKESNAIL_STATIC_ASSERT(sizeof(QuakeSnailArena) <= QUAKESNAIL_ARENA_MAX_BYTES, "QuakeSnailArena must fit under 2.0 MB SRAM");
#if defined(__wasm32__) || (defined(UINTPTR_MAX) && (UINTPTR_MAX == 0xFFFFFFFFFFFFFFFFULL))
QUAKESNAIL_STATIC_ASSERT(sizeof(QuakeSnailArena) == QUAKESNAIL_ARENA_SIZE_BYTES, "QuakeSnailArena size must be 1,758,016 bytes across 64-bit native & wasm32");
#endif

/* ========================================================================= */
/* Arena Lifecycle & Metadata Functions (4 symbols)                          */
/* ========================================================================= */

/**
 * @brief Resets and returns a pointer to the static 64-byte aligned global QuakeSnailArena.
 *        Performs zero dynamic heap allocations.
 * @return Non-null 64-byte aligned pointer to the process-global QuakeSnailArena.
 */
QuakeSnailArena *quakesnail_arena_new(void);

/**
 * @brief Resets the global QuakeSnailArena if @p arena matches the static global instance.
 * @param arena Pointer previously returned by quakesnail_arena_new() (no-op if NULL).
 */
void quakesnail_arena_free(QuakeSnailArena *arena);

/**
 * @brief Resets all station slots, ring heads, picks, clusters, and masks inside @p arena.
 * @param arena 64-byte aligned pointer to a QuakeSnailArena (no-op if NULL or misaligned).
 */
void quakesnail_arena_reset(QuakeSnailArena *arena);

/**
 * @brief Returns sizeof(QuakeSnailArena) in bytes (1,758,016 on 64-bit platforms).
 */
size_t quakesnail_get_arena_size_bytes(void);

/* ========================================================================= */
/* Stage 1: Station Registration, Filtering & 1-Sample Causal Deferral (4)   */
/* ========================================================================= */

/**
 * @brief Registers a new seismic station slot in @p arena.
 * @param arena 64-byte aligned pointer to an initialized QuakeSnailArena.
 * @param station_id Caller-assigned integer station identifier.
 * @param lat_deg Station latitude in degrees (must be finite).
 * @param lon_deg Station longitude in degrees (must be finite).
 * @param alt_m Station elevation in meters (must be finite).
 * @return Assigned station index [0, 255], -1 on null/misaligned arena, -2 if full, -3 on non-finite coordinates.
 */
int32_t quakesnail_register_station(
    QuakeSnailArena *arena,
    int32_t station_id,
    float lat_deg,
    float lon_deg,
    float alt_m
);

/**
 * @brief Pushes one raw waveform sample through all 3 filter bands, Beltrami/Morse impulse
 *        gating, 1-sample causal deferral, and periodic microseism quarantine.
 * @param arena 64-byte aligned pointer to an initialized QuakeSnailArena.
 * @param station_idx Station slot index in [0, num_stations).
 * @param raw_sample Raw waveform sample (non-finite values are safely neutralized).
 * @param dt Sample interval in seconds (defaults to 50 Hz if non-positive or non-finite).
 * @param out_pick Optional pointer receiving the emitted PickSlot on P-wave onset (may be NULL).
 * @return QUAKESNAIL_CLASSIFICATION_* (>= 0), -1 on null/misaligned pointer, or -2 on invalid station index.
 */
int32_t quakesnail_push_sample(
    QuakeSnailArena *arena,
    int32_t station_idx,
    float raw_sample,
    float dt,
    PickSlot *out_pick
);

/**
 * @brief Processes a contiguous batch of waveform samples for one station and filter band.
 * @param arena 64-byte aligned pointer to an initialized QuakeSnailArena.
 * @param station_idx Station index in [0, num_stations).
 * @param band_idx Filter band index in [0, QUAKESNAIL_NUM_BANDS).
 * @param samples Pointer to @p count contiguous f32 samples (must be aligned if @p count > 0).
 * @param count Number of samples to process.
 * @return Last QUAKESNAIL_CLASSIFICATION_* code (>= 0), -1 on invalid arena, or -2 on invalid arguments.
 */
int32_t quakesnail_process_station_waveform(
    QuakeSnailArena *arena,
    size_t station_idx,
    size_t band_idx,
    const float *samples,
    size_t count
);

/**
 * @brief Processes a contiguous batch of raw waveform samples across all 3 filter bands,
 *        Beltrami/Morse impulse gating, 1-sample causal deferral, and periodic microseism
 *        quarantine in a single C-ABI call, stamping exact arrival timestamps.
 * @param arena 64-byte aligned pointer to an initialized QuakeSnailArena.
 * @param station_idx Station index in [0, num_stations).
 * @param samples Pointer to @p count contiguous aligned f32 samples (disjoint from @p arena).
 * @param count Number of samples in the batch.
 * @param start_time_s Timestamp (seconds) of `samples[0]`.
 * @param dt Sample interval in seconds (defaults to 50 Hz if non-positive or non-finite).
 * @param out_picks Optional caller buffer receiving up to @p max_out_picks emitted PickSlots.
 * @param max_out_picks Capacity of @p out_picks buffer.
 * @param out_num_picks Optional pointer receiving total picks emitted during this batch.
 * @return Last QUAKESNAIL_CLASSIFICATION_* code (>= 0), -1 on invalid arena/output ptr, -2 on invalid args.
 */
int32_t quakesnail_push_samples_batch(
    QuakeSnailArena *arena,
    int32_t station_idx,
    const float *samples,
    size_t count,
    double start_time_s,
    float dt,
    PickSlot *out_picks,
    size_t max_out_picks,
    uint32_t *out_num_picks
);

/* ========================================================================= */
/* Stage 2: Multi-Wavefront so(C) Triad Phase Association (2 symbols)        */
/* ========================================================================= */

/**
 * @brief Associates active picks in @p arena into earthquake clusters using the arena's
 *        so(C) skew-symmetric bilinear triad tensor.
 * @param arena 64-byte aligned pointer to an initialized QuakeSnailArena.
 * @param max_clusters Reserved upper bound on clusters (clamped by QUAKESNAIL_MAX_CLUSTERS).
 * @return Number of associated picks (>= 0), or -1 on null/misaligned arena.
 */
int32_t quakesnail_associate_phases(
    QuakeSnailArena *arena,
    size_t max_clusters
);

/**
 * @brief Associates wavefronts with an optional caller-supplied 8x8x8 so(C) cascade tensor.
 * @param arena 64-byte aligned pointer to an initialized QuakeSnailArena.
 * @param w_rec Optional pointer to 512 finite floats (CASCADE_DIM^3); pass NULL to keep existing tensor.
 * @param out_cluster Optional pointer receiving the most recently created/updated ClusterSlot (may be NULL).
 * @return Number of associated picks (>= 0), -1 on invalid pointer/alignment, or -3 on non-finite tensor.
 */
int32_t quakesnail_associate_wavefronts(
    QuakeSnailArena *arena,
    const float *w_rec,
    ClusterSlot *out_cluster
);

/* ========================================================================= */
/* Stage 3: 3D Raytracing & Damped Huber-IRLS Hypocenter Inversion (3)       */
/* ========================================================================= */

/**
 * @brief Runs Fibonacci-sphere seeding and damped Huber-IRLS 3D hypocenter inversion
 *        with analytical 4x4 posterior covariance for the specified cluster.
 * @param arena 64-byte aligned pointer to an initialized QuakeSnailArena.
 * @param cluster_idx Cluster index in [0, num_clusters).
 * @param out_hypo Non-null aligned pointer receiving the HypocenterResult.
 * @return 0 on success, -1 on invalid arena or fewer than 4 picks, -2 on invalid cluster/output pointer.
 */
int32_t quakesnail_invert_hypocenter(
    QuakeSnailArena *arena,
    size_t cluster_idx,
    HypocenterResult *out_hypo
);

/**
 * @brief Runs damped Huber-IRLS hypocenter inversion with explicit ridge parameter and
 *        iteration budget, returning flat parameter and 3x3 spatial covariance arrays.
 * @param arena 64-byte aligned pointer to an initialized QuakeSnailArena.
 * @param cluster_idx Cluster index in [0, num_clusters).
 * @param lambda_ridge Non-negative finite Tikhonov damping parameter.
 * @param max_iter Positive maximum IRLS iterations (clamped internally to [4, 20]).
 * @param out_lat_lon_depth_time Optional pointer to 4 floats [lat_deg, lon_deg, depth_km, origin_time_s].
 * @param out_covariance_3x3 Optional pointer to 9 floats (row-major 3x3 spatial covariance block).
 * @return 0 on success, -1 on invalid pointer or < 4 picks, -2 on invalid parameters/cluster index.
 */
int32_t quakesnail_invert_hypocenter_huber(
    QuakeSnailArena *arena,
    int32_t cluster_idx,
    float lambda_ridge,
    int32_t max_iter,
    float *out_lat_lon_depth_time,
    float *out_covariance_3x3
);

/**
 * @brief Computes 3D minimum-time pseudo-bending raytracing across 1D PREM + 3D subducting
 *        slab + mantle plume.
 * @param src_xyz Non-null pointer to 3 finite floats [src_lat_deg, src_lon_deg, src_depth_km].
 * @param rcv_xyz Non-null pointer to 3 finite floats [rcv_lat_deg, rcv_lon_deg, rcv_depth_km].
 * @param phase Seismic phase code (QUAKESNAIL_PHASE_P, QUAKESNAIL_PHASE_S, QUAKESNAIL_PHASE_PKP, QUAKESNAIL_PHASE_PKIKP).
 * @param slab_dip_deg Finite subducting slab dip angle in degrees.
 * @param slab_azimuth_deg Finite subducting slab strike/azimuth in degrees.
 * @param out_ray_xyz Optional pointer to num_nodes*3 floats receiving Earth-centered Cartesian nodes (km).
 * @param num_nodes Number of ray nodes (must be > 0; clamped internally to [8, QUAKESNAIL_RAY_DISCRETIZATION]).
 * @param out_travel_time Non-null pointer receiving integrated travel time in seconds.
 * @return 0 on success, -1 on null/misaligned pointer, -2 on non-finite inputs or non-positive @p num_nodes.
 */
int32_t quakesnail_raytrace_prem_slab(
    const float *src_xyz,
    const float *rcv_xyz,
    int32_t phase,
    float slab_dip_deg,
    float slab_azimuth_deg,
    float *out_ray_xyz,
    int32_t num_nodes,
    float *out_travel_time
);

#ifdef __cplusplus
}
#endif

#endif /* QUAKESNAIL_H */
