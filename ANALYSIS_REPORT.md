# Radiation propagation dataset analysis

## Scope and data checks

The analysis uses all three high-time-resolution FAST datasets for spatial dynamics and
all 91 released MAIN datasets for long-run event statistics. FAST contains 26 measured
qubits at 3 us intervals. MAIN contains 600,000 cycles per file at 100 us intervals.

There is a documentation inconsistency worth preserving explicitly: `README.txt` and
the paper describe 26 qubits, FAST has 26 binary qubit columns, but MAIN has 27 binary
qubit columns and its final total equals the sum of all 27. Because only 26 coordinates
are listed, MAIN is used only for temporal statistics here. Spatial results use FAST.

Errors are measurements of 0 after preparation in state 1, so the code uses
`error = 1 - measured_bit`.

## Main conclusions

1. **The time resolution is sufficient for observable hotspot expansion, but not for a
   defensible microscopic phonon velocity.** The initial jump occurs within tens of us,
   while the spatial profile continues broadening for roughly 1.2--1.6 ms. A threshold
   crossing construction gives apparent speeds from 4.5 to 57.5 m/s. This more than
   tenfold dependence on an arbitrary threshold means those values should be called
   *apparent hotspot expansion speeds*, not material propagation speeds.

2. **All three FAST events begin at different localized positions and then become
   chip-wide.** Their 300 us-smoothed error counts rise from baselines of 3.06--3.12 to
   peaks of 14.22--16.36 errors. The detected rise-to-peak times are 1.191, 1.245 and
   1.575 ms.

3. **A single time-independent stretched exponential does not persist.** With the
   epicenter fixed from the initial 300 us window, the early fitted beta values are
   2.12--2.23 (approximately Gaussian), whereas by 7.5 ms they are 1.26--1.56 and by
   15 ms they are 1.15--1.60. The scale lambda generally grows: from 2.55--3.76 mm at
   0.15 ms to 3.68--5.56 mm at 15 ms. Thus the profile broadens and develops a heavier
   tail during recovery. The fitted central amplitude also falls at late times.

4. **Centroid choice materially changes the inferred source.** The weighted centroids
   `(row, column)` are `(5.15, 6.27)`, `(5.50, 4.93)`, `(4.15, 6.26)`, while joint
   binomial-likelihood epicenters are `(5.42, 7.04)`, `(4.16, 2.99)`, `(2.12, 5.76)`.
   Events 1 and 2 show especially large shifts because a centroid is pulled toward the
   array interior as the disturbance becomes widespread.

5. **Centroid-free prediction is competitive and often better.** A pairwise spatial
   kernel has leave-one-qubit-out RMSE 0.086--0.098 in excess error probability, versus
   0.148--0.209 for a leave-one-qubit-out radial-centroid model. A Mantel permutation
   test finds strong pairwise spatial smoothness for event 2 (`p=0.001`) and weaker,
   inconclusive evidence for events 0 and 1 (`p` about 0.07). The early weighted spatial
   covariance has anisotropy ratios 1.85--2.12, so a circular radial model is also an
   incomplete description, although sparse irregular sampling contributes to this value.

6. **The long-run statistics reproduce the paper's main temporal claims.** With a 20 ms
   exponential matched filter, threshold 2 and 200 ms event separation, 438 events are
   detected in 5,460 s (one per 12.47 s). The 349 within-dataset intervals have mean
   9.21 s and are consistent with an exponential distribution (`KS p=0.907`). For 315
   stronger events, fitted decay time has median 26.16 ms and interquartile range
   24.69--28.42 ms. Exact event count is method-sensitive: changing the event separation
   from 50 to 500 ms changes the count from 603 to 421.

## Interpretation of the stretched-exponential result

The early 0--300 us snapshot is close to Gaussian. With a fixed centroid, Gaussian is
slightly AIC-preferred or effectively tied in two events, while the stretched model is
preferred over a simple exponential. At later times the free-beta stretched model is
usually clearly preferred over both beta=1 and beta=2. This does not contradict a pooled
fit in which a stretched exponential beats a Gaussian: pooling multiple time slices can
mix a narrow early profile with a broader late profile and itself create a heavy-tailed
radial curve.

The fitted parameters are not fully independent. Early fits often place `A` at its upper
bound because there is no measurement exactly at the inferred impact point. Lambda and
beta consequently trade off. The output includes 100-replicate parametric-bootstrap 95%
intervals, but systematic uncertainty from the source definition and sparse chip geometry
is larger than those conditional intervals.

## Method comparison

| Method | What it measures | Main advantage | Main limitation |
|---|---|---|---|
| Weighted centroid | Center of observed excess error | Simple and stable | Self-influence and inward bias |
| Leave-one-qubit-out centroid | Radius without using a qubit in its own center | Removes direct self-reference | Still assumes one circular source |
| Joint radial likelihood | Source and radial profile fitted to individual 0/1 observations | Best early in-sample likelihood | Source/shape trade-off; optimistic in-sample score |
| Pairwise kernel | Predicts each qubit from nearby qubits | No epicenter assumption; best LOOCV RMSE here | Does not directly return a source |
| Wavefront threshold crossing | First threshold-crossing time versus radius | Gives an intuitive expansion measure | Speed varies strongly with smoothing and threshold |

## Reproducibility

The follow-up threshold-free arrival-time and wavefront analysis is documented in
`WAVEFRONT_REPORT.md`.

Run:

```bash
python3 extract_main_totals.py
MPLBACKEND=Agg python3 analyze_main.py
MPLBACKEND=Agg python3 analyze_fast.py
MPLBACKEND=Agg python3 analyze_wavefront.py --bootstrap 100
```

Important outputs are in `analysis_results/`:

- `fast_event_*_spacetime.png`: shot-time trace and four spatial snapshots
- `stretched_parameters_over_time.png`: A, lambda, beta and effective radius
- `fast_event_summary.csv`: event timing, positions and centroid-free metrics
- `spatial_model_comparison.csv`: early-window radial model comparison
- `stretched_parameters_over_time.csv`: time-resolved fits, bootstrap intervals and AIC differences
- `wavefront_speed_sensitivity.csv`: threshold-dependent apparent speeds
- `main_summary.csv` and `main_event_statistics.png`: long-run checks
- `main_events.csv`: all detected MAIN events and fitted decay parameters

## Reference

The event detector follows the matched-filter description in McEwen et al.,
"Resolving catastrophic error bursts from cosmic rays in large arrays of superconducting
qubits," arXiv:2104.05219 / Nature Physics 18, 107--111 (2022):
https://arxiv.org/abs/2104.05219
