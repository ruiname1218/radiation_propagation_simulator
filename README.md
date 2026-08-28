# Radiation Propagation Simulator

A configurable phenomenological simulator and validation toolkit for correlated
radiation-induced disturbances in superconducting-qubit arrays.

The simulator varies five principal axes:

- spatial shape;
- apparent propagation speed or diffusion coefficient;
- maximum affected distance;
- epicenter location;
- disturbance strength and recovery.

The default temporal backend remains the validated empirical response model. An
experimental quasiparticle backend is also available; it treats the existing
spatial/wavefront field as a per-qubit QP generation rate, solves
`dx_qp/dt = -r*x_qp^2 - s*x_qp + g(t)`, and maps `x_qp` through effective `T1` to
the observation probability. Run it with:

```bash
python3 simulate_events.py \
  --profile profiles/google_general_spatial_v5_qp_ode.json \
  --n-events 32 --seed 20260825 --output simulation_qp_ode
```

This backend is physics-informed but not yet calibrated to Google QP measurements
or selected on held-out data. See [QP_ODE_MODEL_JA.md](QP_ODE_MODEL_JA.md).

It also supports circular or elliptical geometry, one or two sources, boundary
image-source reflections, coordinate-correlated arrival jitter, hierarchical
run/event baselines, and time-correlated spatial residuals.

## Important scope

This is a data-calibrated phenomenological generator, not a microscopic phonon
transport solver. It is intended for GNN pretraining, stress tests, and comparison
of epicenter estimators. Apparent wavefront speed is the expansion speed of the
measured qubit-error response, not a direct phonon group velocity.

## Main results

- A 315-event MAIN bank was extracted for temporal validation, using dataset-grouped
  calibration, validation, and held-out test splits.
- On 53 held-out MAIN events, the corrected hierarchical profile covered 53/53 raw
  temporal curves and 53/53 normalized temporal shapes within its 95% simulation
  region. Coverage is reported together with nearest-event errors because a broad
  simulation distribution can increase coverage without improving closeness.
- Across five-seed leave-one-FAST-event-out wavefront comparisons, sharp ballistic
  fronts were selected in 15/15 evaluations. These are three unique real events times
  five simulation seeds, not 15 independent observations. Arrival shape and apparent
  speed were in range for 15/15 evaluations, while rise width was in range for 10/15.
- The latest FAST profile reduced mean nearest spatial-excess RMSE to 0.1459 and
  placed all three available FAST spatial maps inside the raw-feature 95% region.

These results do not establish external validity across chips: only three FAST events
are available, and MAIN has 27 measured channels but only 26 published coordinates.
The MAIN spatial profiles explicitly assume zero-based channel 26 is the undocumented
extra channel; use `--excluded-main-channel` to audit alternative mappings.

## Quick start

```bash
python3 -m pip install -r requirements.txt
python3 simulate_events.py --profile profiles/google_fast_wavefront.json \
  --n-events 256 --seed 20260815 --output simulation_fast_wavefront
MPLBACKEND=Agg python3 evaluate_simulator_fidelity.py \
  --simulation simulation_fast_wavefront
```

Run the tests:

```bash
python3 -m unittest -v
```

## Syndrome generation

The recommended circuit-level path evaluates the QP field directly on a Stim
QEC layout. It integrates inverse T1 over each QEC round, then splits the
equivalent T1/T2 Pauli channel across the circuit's TICK intervals:

```text
radiation/control event -> g(t,q) -> QP ODE -> device/qubit T1/T2
 -> duration-aware gate-sliced Pauli channel
 -> Stim reset/CNOT/measurement -> detectors + logical observable
```

```bash
python3 stim_circuit_syndromes.py \
  --profile profiles/generic_qec_qp_ode.json \
  --stim-config stim_surface_code_config.json \
  --n-events 8 --output simulation_stim_surface_code
```

This path uses all active data and ancilla qubits from the generated code, not
the 26 Google observation coordinates. Change `distance`, `rounds`, the Stim
memory task, physical qubit pitch, and circuit noise in
`stim_surface_code_config.json`. It writes actual Stim detector samples,
raw circuit measurement records, logical-observable flips, the T1 and Pauli
channel used at every round/qubit,
and auditable `.stim` circuit files. The generic profile samples event onset
times and includes no-radiation controls. The default 2048-round window includes
pre-event rounds and the event peak, but it usually ends before substantial
physical recovery. Use the separate 50 ms configuration when recovery or
quarantine duration is the quantity of interest:

```bash
python3 stim_circuit_syndromes.py \
  --profile profiles/generic_qec_qp_ode_long_recovery_50ms.json \
  --stim-config stim_surface_code_long_recovery_50ms_config.json \
  --output simulation_stim_long_recovery
```

The long configuration uses round-boundary injection to keep 50,000 rounds
tractable. Use the default gate-sliced configuration for within-round propagation
and the long configuration for recovery-time studies; they answer different
questions.

Optional PyMatching decoding uses one fixed baseline circuit-noise model across all events.
The baseline model includes the pre-event T1/T2 channel instead of using the bare
Stim template alone.
An event-specific oracle decoder is available only through the explicit
`mode="oracle_event", allow_oracle=true` opt-in and must be reported as an
optimistic upper bound. Radiation channels can be restored to the old
round-boundary approximation with `radiation_channel.timing="round_boundary"`.

Every run writes `run_manifest.json` with source/config SHA-256 hashes, seeds,
package versions, the Git commit and dirty state, and the template-circuit hash.
The gate-sliced path uses round-averaged T1/T2 and configurable physical durations
for every TICK interval. Each channel is placed after that interval's ideal gate
moment and before the next TICK/measurement boundary. An experimental frequency-shift branch provides an explicit
per-slice Pauli-twirled approximation, but not exact coherent evolution. The model
still omits leakage and microscopic phonon transport. It is a phenomenological
stress-test generator until its absolute QP/T1 scale is independently calibrated.
Profiles that post-hoc match QP generation to sampled target peaks are rejected by
this circuit CLI unless `--allow-peak-matched-qp` is supplied explicitly.
Nonzero Stim depolarizing channels are accepted only when the config explicitly
declares that they are residual control noise excluding T1/T2; this prevents an
inclusive hardware error rate from silently double-counting the QP-derived channel.
The saved `qp_generation_rate_per_us` is a local density-like proxy sampled at
qubit coordinates, not deposited energy and not a quantity to sum over qubits.

Circuit dataset generation now requires one immutable device/qubit T1/T2/frequency
map across events. The generic profile uses a 100 us / 200 us / 5 GHz reference
device with persistent per-qubit variation and zero run/event hardware drift.
Use `--allow-varying-hardware` only for an explicitly labeled device-population or
drift experiment.

The scalable Stim channel is PTGAD, so its non-unital approximation error is
validated separately against an exact density-matrix generalized-amplitude-damping
model on repeated X/Z parity checks:

```bash
python3 qec_channel_validation.py
```

The validation enumerates all measurement branches without Monte Carlo noise and
writes detector-distribution TV distance, detector probability error, covariance,
and data-memory error. It shows that PTGAD is useful as a fast stress-test channel,
but strong T1 bursts can have substantial state-dependent differences. Every Stim
output records its minimum/median T1, the fraction below 50/30 us, and a strong-burst
warning instead of claiming exact amplitude-damping fidelity.

The optional syndrome layer supports two data-fault backends.  The legacy
`response_excess` backend converts the simulated RReCS response into
phenomenological Pauli faults.  The physics-informed `t1_pauli` backend converts
the QP model's dynamic T1/T2 channel directly into spatially and temporally varying
X/Y/Z probabilities.  Both produce CSS stabilizer syndromes and temporal detection
events.

```bash
python3 simulate_events.py --profile profiles/google_general_spatial_v5.json \
  --n-events 32 --seed 20260818 \
  --syndrome-config syndrome_config.json --syndrome-seed 41 \
  --output simulation_with_syndromes
```

This writes `syndrome_events.npz` and `syndrome_metadata.json`. The bundled
`graph_repetition_proxy` creates 35 spatial pair-parity checks over the 26 published
qubit coordinates. It is not the Google surface-code layout, and its RReCS-to-Pauli
mapping is not yet calibrated to hardware syndrome data. Simulator samples are
interpolated onto fixed-duration QEC rounds, and time-dependent baseline drift is
removed before radiation faults are sampled. Custom commuting CSS checks can be
supplied for a real code topology. See
[SYNDROME_README_JA.md](SYNDROME_README_JA.md).

Run the T1/T2 Pauli-twirled path with the QP profile:

```bash
python3 simulate_events.py \
  --profile profiles/google_general_spatial_v5_qp_ode.json \
  --n-events 4 --seed 20260825 \
  --syndrome-config syndrome_t1_pauli_config.json --syndrome-seed 41 \
  --output simulation_t1_syndromes
```

The older `generate_syndromes.py` T1 path remains a fast algebraic proxy for
comparison. The new `stim_circuit_syndromes.py` path performs the circuit operations,
but its QP and hardware-noise parameters still require device calibration before it
can be interpreted as a quantitative hardware prediction.

## Profiles

- `profiles/generic.json`: generic superconducting-array profile
- `profiles/google_fast.json`: Google FAST phenomenological profile
- `profiles/google_fast_wavefront.json`: LOEO-selected wavefront mixture profile
- `profiles/google_main_calibrated.json`: grouped-calibration MAIN temporal profile
- `profiles/google_general_spatial_v5.json`: recommended same-device Google MAIN
  temporal/spatial profile, conditional on the channel-mapping assumption above
- `profiles/google_general_spatial_v5_qp_ode.json`: experimental QP-ODE temporal
  backend layered on the v5 Google spatial/population model
- `profiles/generic_qec_qp_ode.json`: device-neutral QP-ODE profile for Stim QEC
  layouts; no Google coordinate correction or per-event target matching
- `profiles/generic_qec_qp_ode_long_recovery_50ms.json`: 50 ms local-QP recovery
  study profile; pair with `stim_surface_code_long_recovery_50ms_config.json`
- `profiles/generic_qec_qp_ode_phase_experimental.json`: optional QP dephasing and
  frequency-shift outputs; pair with `stim_surface_code_phase_experimental_config.json`
  and do not interpret it as calibrated 2021 Google phase data
- `profiles/legacy_smooth.json`: legacy smooth single-source behavior

## Reports

- [Dataset analysis](ANALYSIS_REPORT.md)
- [Simulator fidelity](SIMULATOR_FIDELITY_REPORT_JA.md)
- [MAIN hierarchical temporal model](MAIN_HIERARCHICAL_RESULT_JA.md)
- [Wavefront simulator evaluation](WAVEFRONT_SIMULATOR_REPORT_JA.md)
- [Wavefront analysis](WAVEFRONT_REPORT.md)
- [Syndrome and detection-event layer](SYNDROME_README_JA.md)
- [QP ODE backend implementation](QP_ODE_MODEL_JA.md)
- [QP ODE initial matched-seed MAIN comparison](QP_ODE_VALIDATION_JA.md)
- [QP ODE comparison figure](qp_ode_validation/main_model_comparison.png)
- [QP ODE detailed evaluation figure (English)](qp_ode_evaluation/qp_ode_evaluation_en.png)
- [QP ODE detailed evaluation figure (Japanese)](qp_ode_evaluation/qp_ode_evaluation_ja.png)
- [QP ODE end-to-end pipeline infographic (English)](infographic/qp_ode_pipeline_en.png)
- [QP ODE end-to-end pipeline infographic (Japanese)](infographic/qp_ode_pipeline_ja.png)
- [Exact GAD versus Stim PTGAD validation](qec_channel_validation/REPORT_JA.md)
- [QEC channel validation figure](qec_channel_validation/qec_channel_validation.png)
- [FAST real-data lambda versus square-root time](analysis_results/lambda_vs_sqrt_time.png)
- [FAST real-data log(lambda squared) versus log(time)](analysis_results/fast_log_lambda_squared_vs_log_time.png)
- [MAIN real-data lambda versus square-root time](analysis_results/main_lambda_vs_sqrt_time.png)
  (assumes zero-based MAIN channel 26 is the undocumented extra channel)
- [MAIN real-data log(lambda squared) versus log(time)](analysis_results/main_log_lambda_squared_vs_log_time.png)

## Data

The original multi-gigabyte archives and extracted raw CSV files are intentionally
excluded from Git. Place `FAST_DATASETS.7z`, `MAIN_DATASETS.7z`, and `T1_DATASETS.7z`
in the repository root to reproduce extraction and analysis. See `README.txt` for the
upstream dataset schema.
