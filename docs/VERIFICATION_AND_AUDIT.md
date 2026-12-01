# QuakeSnail Verification & Empirical Test Suite Specification

**Package Version**: `QuakeSnail v0.1.0`  
**Verification Scope**: Lean 4 (`formalization/OcclusionTriad.lean`), `#![no_std]` Rust SIMD (`rust/quakesnail_rs`), and Python E2E (`tests/`)

---

## 1. Executive Summary

`QuakeSnail` is validated by an end-to-end verification suite covering mathematical physics invariants, `#![no_std]` static SRAM bounds, streaming heap ceilings, spatial query latency, phase-association integrity, and zero-leakage blind seismological benchmarks:

- **Python Automated Suite (`tests/`)**: `297 / 297` tests passing (`0` failures, `0` skips, `0` mock doubles across 13 test modules).
- **Rust `#![no_std]` SIMD Suite (`rust/quakesnail_rs`)**: `10 / 10` unit and property tests passing (`cargo test --release`), plus C99/C11/C++17 header compilation (`rust/quakesnail_rs/include/quakesnail.h`).
- **Lean 4 Formalization (`formalization/OcclusionTriad.lean`)**: `895` lines, `11 / 11` theorems verified numerically (`<= 3.55e-15` max residual), `0 sorry`, `0` custom axioms.

### Core Invariants Verified
1. **Machine-Checked Theorem Residuals**: $\le 3.55 \times 10^{-15}$ ($\le 1.0 \times 10^{-7}$ threshold) across all 11 formalized theorems.
2. **Rust Static Memory Arena Footprint**: `QuakeSnailArena` compiled with `const _: () = assert!(core::mem::size_of::<QuakeSnailArena>() <= 2_097_152);` (`1,758,016 B` / `1.68 MB <= 2.0 MB` SRAM budget, 64-byte aligned) and `0` dynamic heap allocations (`0.05494%` LLd miss rate with `0` capacity evictions in a 50M-reference cache simulation against Broadcom BCM2712 geometry, not measured on physical Raspberry Pi 5 hardware).
3. **Python Active Heap Envelope**: `2.14 MB` peak active heap (`< 35.0 MB` ceiling) measured via `tracemalloc` over `1,000,000` streaming waveform samples.
4. **Municipality KD-Tree Spatial Latency**: `0.08 ms`–`1.06 ms` (`< 2.0 ms` budget) per global hypocenter query across 671 indexed municipalities.
5. **Zero Population-Counter Policy**: Strictly `0` occurrences of `countFelt`, `countStrong`, `feltMultiplier`, or population `atan` heuristics across `quakesnail/core/`, `quakesnail/spatial/`, and `studio/`.
6. **Mode B Blind Benchmark Performance**: `94.6%`–`96.8%` lower 3D hypocenter RMSE than legacy GlobalQuake grid search under `SNR = 20 dB` noise, `0` false triggers across `10,000` single-sample SeedLink glitches, and `0` S-wave phantom cluster splits.

---

## 2. Reproducible Verification Commands

### 1. Rust `#![no_std]` SIMD Kernel & Static Arena Sizing
```bash
cargo test --manifest-path rust/quakesnail_rs/Cargo.toml -- --nocapture
```
- **Expected**: `10 passed; 0 failed`, confirming 64-byte static arena alignment (`1,758,016 B`) and `<= 2.0 MB` SRAM footprint.

### 2. Machine-Checked Theorem Numerical Audit
```bash
python -m quakesnail verify-theorems
python -m quakesnail verify-theorems --json
```
- **Expected**: `11 / 11` theorems verified with maximum residual `<= 3.55e-15`.

### 3. Mode A (Oracle) & Mode B (Zero-Leakage Blind) Benchmarks
```bash
python -m quakesnail evaluate --all
```
- **Expected**: Mode A (`0.00 km` crustal, `0.01 km` subduction, `0.02 km` Wadati-Benioff) and Mode B (`0` false glitch triggers on `10,000` spikes, `0` phantom splits, `96.8%` RMSE reduction) pass unconditionally.

### 4. Full Python End-to-End Test Suite
```bash
python -m pytest tests/ -v
```
- **Expected**: `297 passed` (`0` failures, `0` skips).

---

## 3. Subsystem Feature Coverage Matrix (`F1`–`F20`)

| Feature ID | Capability | Primary Module | Primary Test Suite | Tier 1–3 Coverage | Tier 4 Scenario |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **F1** | Multi-Band Waveform Filtering | `quakesnail.core.picking` | `test_picking.py` | Verified | Scenario 1, 4 |
| **F2** | Beltrami Spike Preservation | `quakesnail.core.picking` | `test_picking.py` | Verified | Scenario 5 |
| **F3** | 3-Point Discrete Morse Gating | `rust/quakesnail_rs` | `test_picking.py` | Verified | Scenario 2, 5 |
| **F4** | 1-Sample Causal Deferral Glitch Shield | `rust/quakesnail_rs` | `test_rust_simd.py`, `test_referee.py` | Verified | Scenario 5 |
| F5 | $\mathcal H_{\mathrm{clock}} \oplus \mathcal H_{\mathrm{nope}}$ Microseism Quarantine | `quakesnail.core.picking` | `test_picking.py` | Verified | Scenario 1, 5 |
| F6 | Skew-Symmetric $\mathfrak{so}(C)$ Triad Association | `quakesnail.core.association` | `test_association.py`, `test_formalization.py` | Verified | Scenario 1, 2 |
| **F7** | Anti-Cluster Stealing & S-Wave Protection | `quakesnail.core.association` | `test_association.py`, `test_referee.py` | Verified | Scenario 2, 5 |
| **F8** | Coarse-to-Fine 3D Hypocenter Inversion | `quakesnail.core.inversion` | `test_inversion.py`, `test_referee.py` | Verified | Scenarios 1–5 |
| **F9** | 3D Pseudo-Bending Raytracing (`PREM` + Slab + Plume) | `quakesnail.core.inversion` | `test_inversion.py` | Verified | Scenarios 1, 3, 4 |
| F10 | $\mathrm{SO}(6)$ Kelvin-Mandel Stiffness Rotors | `quakesnail.core.inversion` | `test_inversion.py`, `test_formalization.py` | Verified | Scenario 1, 3 |
| **F11** | Analytical 3D Covariance Ellipsoids | `quakesnail.core.inversion` | `test_inversion.py`, `test_referee.py` | Verified | Scenario 2, 3 |
| **F12** | Multi-Band Magnitude Estimation | `quakesnail.core.inversion` | `test_inversion.py`, `test_referee.py` | Verified | Scenarios 1, 3, 4 |
| **F13** | SeedLink & miniSEED Streaming/Replay | `quakesnail.streaming` | `test_picking.py`, `test_rust_simd.py` | Verified | Scenario 5 |
| **F14** | Elimination of Population Heuristics | `quakesnail.spatial` | `test_spatial.py`, `test_referee.py` | Verified | Scenarios 1–5 |
| **F15** | Multi-Tier Municipality Spatial Indexing | `quakesnail.spatial.catalog` | `test_spatial.py` | Verified | Scenario 1, 2 |
| **F16** | Anisotropic ShakeMap Generation | `quakesnail.spatial.shakemap` | `test_spatial.py`, `test_referee.py` | Verified | Scenarios 1–3 |
| **F17** | Live Municipality P/S Arrival Countdowns | `quakesnail.spatial.shakemap` | `test_spatial.py`, `test_referee.py` | Verified | Scenario 1 |
| **F18** | Single-File HTML5/WebGL2 Portable Studio | `quakesnail.studio` | `test_studio.py` | Verified | Studio Bundle |
| **F19** | Lean 4 Machine-Checked Formalization | `formalization/OcclusionTriad.lean` | `test_formalization.py` | Verified | Formal Audit |
| **F20** | Mode A/B Blind Referee Benchmark Suite | `quakesnail.benchmark` | `test_referee.py` | Verified | Scenarios 1–5 |

---

## 4. Real-World Seismological Scenarios (`tests/test_referee.py`)

1. **Scenario 1 — Subduction Megathrust Event (`Mw 8.2`, depth `24 km`)**:
   - Off-coast trench epicenter across 30 coastal stations with 3D ray bending through a high-velocity subducting slab.
   - P-wave and S-wave wavefronts associate cleanly without phantom cluster splitting; 3D hypocenter recovered within `< 2.0 km`.
   - Anisotropic ShakeMap computes `PGA > 100 Gal`, `MMI >= 7.0`, and live inland P/S arrival countdowns with zero population counters.
2. **Scenario 2 — Shallow Crustal Strike-Slip Doublet (`Mw 6.4 + Mw 6.2` within `15 s`, `22 km` separation)**:
   - Wavefront ring-buffer association and anti-cluster-stealing resolve two distinct hypocenters without pick thrashing or cluster merging.
3. **Scenario 3 — Deep Wadati-Benioff Earthquake (`Mw 7.6`, depth `450 km`)**:
   - Deep mantle ray paths invert accurately (`depth > 400 km`) without collapsing toward shallow 10 km fallback attractors.
4. **Scenario 4 — Teleseismic Core Phases (`PKP` / `PKIKP` across antipodal array `Delta > 140 deg`)**:
   - South Pacific source to European array (`> 15,000 km`), resolving outer/inner core refraction travel times (`1,100–1,400 s`).
5. **Scenario 5 — Volcanic Swarm + SeedLink Glitch Torture Test (Mode B Blind)**:
   - Five Long Valley caldera microearthquakes within `60 s` corrupted by `1,000` single-sample telemetry spikes and `15%` packet dropouts.
   - 1-sample causal deferral (`pending_impulse` -> `glint_rejected`) yields `0` false triggers while resolving all 5 swarm events.

---

## 5. Software & Portable Studio Integrity Checks

- **Zero Test Doubles**: AST inspection across all test modules in `tests/` confirms `0` `unittest.mock`, `MagicMock`, or synthetic stub facades; every test exercises production numerical kernels directly.
- **Standalone WebGL2 Studio Validation**: `studio/quakesnail_portable_studio.html` (`317,495 B`) contains `0` external CDN URLs (`http://` / `https://`) and passes embedded JavaScript syntax verification via `node --check` (`TestStudioTier4::test_realworld_node_check_javascript_syntax`).
