# Shape, wavefront and speed analysis

## What was fitted

For every qubit in each of the three FAST events, the binary 0/1 observations were
aggregated into 30 us bins and fit with a binomial logistic-rise model. The fitted
mid-rise time `t50` is a threshold-free arrival-time summary. One hundred parametric
bootstrap replicates give uncertainty for each qubit.

Wavefront fits exclude qubits whose fitted event amplitude is below 0.15 or whose fitted
rise width exceeds 500 us. This retains 23/26, 25/26 and 22/26 qubits for events
0, 1 and 2. Circular ballistic, circular diffusive (`t proportional to r^2`), elliptical
ballistic, planar and no-spatial-wavefront (constant arrival time) models are compared
with leave-one-qubit-out prediction.

## Results

| Event | Best LOOCV model | LOOCV RMSE | Circular apparent speed | Circular source (row, column) |
|---|---:|---:|---:|---:|
| 0 | elliptical, close to circular | 111 us | circular baseline 15.1 m/s | circular: (5.51, 6.91) |
| 1 | circular, essentially tied with diffusive | 102 us | 26.5 m/s | (3.68, 3.47) |
| 2 | elliptical | 114 us | circular baseline 13.3 m/s | circular: (3.11, 6.49) |

For event 1, circular and diffusive LOOCV RMSE differ by less than 1 us, so the data do
not distinguish ballistic from diffusive propagation. For event 2, elliptical improves
LOOCV RMSE by about 12 us but places its source at the optimization boundary outside
the observed array. This is evidence for directional structure, but not a reliable
finite epicenter or axis ratio. Event 0 is the cleanest finite circular wavefront.

The constant-arrival model has LOOCV RMSE 130, 123 and 197 us. Spatial wavefront models
improve those values to 111, 102 and 114 us. Thus all three events contain arrival-time
structure, strongest in event 2, but residual errors of roughly 0.1--0.13 ms remain.

The circular speeds from the filtered fits are 15.1, 26.5 and 13.3 m/s. Their conditional
95% bootstrap intervals are 12.8--18.3, 20.9--33.8 and 11.0--16.8 m/s. The continuous
radial-power estimates `t=t0+c*r^gamma` give gamma 0.77, 2.15 and 1.87, but have worse
LOOCV than the simpler winning models and should not be treated as precise exponent
measurements. Bootstrap samples are stored in `wavefront_bootstrap.csv`. These speeds
describe propagation of the measured qubit-error response. They are not direct phonon
group velocities: each t50 includes local quasiparticle generation, qubit response,
30 us binning and logistic-fit uncertainty.

## Shape conclusion

Together with the time-resolved radial fits in `ANALYSIS_REPORT.md`, the data favor a
two-stage description:

1. a localized, approximately Gaussian initial response (`beta` about 2.1--2.2);
2. expansion across the chip over roughly 1--1.6 ms, followed by a broader,
   heavier-tailed recovery profile (`beta` about 1.1--1.6 at late times).

The three events do not support one universal wavefront geometry. Event 0 is reasonably
circular, event 1 cannot distinguish linear-radius from squared-radius timing, and event
2 contains directional/boundary structure. A simulator should therefore vary geometry
and propagation law rather than encode one fixed speed and circular shape.

## Outputs

- `analysis_results/qubit_arrival_times.csv`: per-qubit logistic parameters and t50 intervals
- `analysis_results/wavefront_model_comparison.csv`: AIC and honest LOOCV metrics
- `analysis_results/wavefront_bootstrap.csv`: conditional circular speed/source replicates
- `analysis_results/wavefront_event_0.png` through `wavefront_event_2.png`: diagnostics
- `analyze_wavefront.py`: reproducible implementation

Run with:

```bash
MPLBACKEND=Agg python3 analyze_wavefront.py --bootstrap 100
```
