# Syndrome・detection-event生成層

## 現在できること

放射線シミュレータから、各QEC roundのPauli fault、stabilizer syndrome、時間差分の
detection eventまで生成できます。data faultには2種類のbackendがあります。

- `response_excess`: RReCS response excessからfault率を作る従来の現象論的backend
- `t1_pauli`: QP backendの時刻・qubit別T1/T2からX/Y/Z確率を直接作るphysics-informed backend

処理は次の順序です。

1. simulator時間軸を固定長のQEC roundへ線形補間する
2. RReCS probabilityから時刻ごとのdrifting baselineを引く
3. 時間率をQEC roundあたりのdata-qubit fault probabilityへ変換する
4. faultをX/Y/Zへ割り当てる
5. Pauli frameをround間で更新する
6. CSS parity-check matrixでX/Z stabilizerを測定する
7. stabilizer measurement errorを加える
8. 初期・最終境界を含む時間差分からdetection eventを作る

この層はまだ回路レベルのsurface-code simulatorではありません。`response_excess`の変換は
現象論的です。`t1_pauli`は物理式に基づきますが、Googleの実syndromeデータによるQP parameter、
pure dephasing、circuit timingの較正前です。

## T1/T2からsyndromeを生成する

G4CMPは使わず、Google較正済みのspatial/wavefront modelをQP生成率`g(t,q)`のproxyとして使います。

```text
Google spatial/wavefront model
  -> g(t,q)
  -> dx_qp/dt = g - s*x_qp - r*x_qp^2
  -> Delta_Gamma1 = C*x_qp
  -> 1/T1 = 1/T1_baseline + Delta_Gamma1
  -> T1/T2 Pauli channel
  -> syndrome / detection events
```

実行例です。

```bash
python3 simulate_events.py \
  --profile profiles/google_general_spatial_v5_qp_ode.json \
  --n-events 4 --seed 20260825 \
  --syndrome-config syndrome_t1_pauli_config.json \
  --syndrome-seed 41 \
  --output simulation_t1_syndromes
```

`t1_pauli`はQP profileを必須とし、選択時には`save_probabilities`と
`save_physics_diagnostics`が自動的に有効になります。empirical profileと誤って組み合わせると、
simulation開始前にエラーにします。

QEC round長を`dt`、pure dephasing timeを`Tphi`とすると、

```text
1/T2 = 1/(2*T1) + 1/Tphi
lambda_xy = exp(-dt/T2)
lambda_z  = exp(-dt/T1)

pX = (1 - lambda_z)/4
pY = (1 - lambda_z)/4
pZ = (1 - 2*lambda_xy + lambda_z)/4
pI = (1 + 2*lambda_xy + lambda_z)/4
```

を各event・round・qubitで計算します。`pure_dephasing_time_us`を省略すると`T2=2*T1`です。
入力時間軸からQEC roundへ移す際は、T1そのものではなく加法的なrelaxation rate`1/T1`を線形補間します。

設定例は`syndrome_t1_pauli_config.json`です。そこにある`qec_round_duration_ms=0.001`と
`pure_dephasing_time_us=100`は実装例であり、対象hardwareのcycle時間とT2測定値へ置き換える必要があります。
短いroundほど保存round数が増えるため、大量生成前にevent数とsimulation時間範囲を調整してください。

## 一括生成

```bash
python3 simulate_events.py \
  --profile profiles/google_general_spatial_v5.json \
  --n-events 32 \
  --seed 20260818 \
  --syndrome-config syndrome_config.json \
  --syndrome-seed 41 \
  --output simulation_with_syndromes
```

通常の`simulated_events.npz`と真値に加えて、次が保存されます。

- `syndrome_events.npz`
- `syndrome_metadata.json`

既にprobabilityを保存したsimulationから後処理することもできます。

```bash
python3 generate_syndromes.py \
  --simulation simulation_with_syndromes/simulated_events.npz \
  --config syndrome_config.json \
  --seed 42 \
  --output another_syndrome_sample
```

## 既定backend

`syndrome_config.json`の既定値は`graph_repetition_proxy`です。公開された26 qubit座標をdata
qubitとみなし、距離1 mmの隣接pairごとにZ parity checkを置きます。現在の座標では26 data
qubits、35 Z checksです。

これは空間的なbit-flip syndromeを生成するためのproxyであり、Googleの実surface-code layout
ではありません。既定のPauli割当もrelaxationに対応するX faultのみです。

## RReCS応答からfault probabilityへの変換

`p_response(t)`をシミュレータの確率、`b_RReCS(t)`を同じ時刻の放射線なし
baseline、`Δt_QEC`をQEC round長とすると、

```text
excess(t) = max(p_response(t) - b_RReCS(t), 0)
p_baseline = 1 - exp(-baseline_rate_per_ms * Δt_QEC)
p_radiation(t) = 1 - exp(-radiation_excess_rate_per_ms * excess(t) * Δt_QEC)
p_fault = 1 - (1 - p_baseline) * (1 - p_radiation)
```

最後に`maximum_probability`で上限を設定します。RReCSの約0.2というbaseline自体をQECの
data fault率には使用しません。`simulate_events.py`は、後処理でもドリフトを正しく除去できるよう
`baseline_probabilities[event,time,qubit]`を`simulated_events.npz`へ保存します。

既定の`qec_round_duration_ms=0.1`、率パラメータは、0.1 ms roundで従来の
`baseline_probability=0.001`、最大応答時の放射線確率約0.05に対応させた初期値です。
hardware logical-error rateを予測する較正値ではありません。実際のcycle長を使う場合は
`qec_round_duration_ms`を変更します。入力simulationの`dt_ms`を変えてもQEC round時間軸と
単位時間あたりの率は変わりません。

旧schemaの`baseline_probability`、`radiation_excess_scale`、
`measurement_error_probability`も読み込めます。この場合も`qec_round_duration_ms`を指定すれば
round配置は固定されます。schema version 2では、ドリフトを放射線応答と誤認しないよう、既定で
`baseline_probabilities`のないarchiveを拒否します。baseline driftを無効化した入力に限り、
`allow_static_response_baseline=true`で静的baselineを明示的に許可できます。schema version 1は
後方互換性のため静的baselineへfallbackし、metadataに警告を記録します。

## Pauli frameとsyndrome

既定の`data_error_model=pauli_frame`では、round `t`のfaultを前roundのframeへXORします。

```text
X_frame(t) = X_frame(t-1) XOR X_fault(t)
Z_frame(t) = Z_frame(t-1) XOR Z_fault(t)
Z-check syndrome(t) = H_Z X_frame(t) mod 2
X-check syndrome(t) = H_X Z_frame(t) mod 2
detection(t) = syndrome(t) XOR syndrome(t-1)
```

最初のroundの直前はall-zero syndromeと仮定します。既定では最後にもall-zeroの理想境界測定を
追加するため、detection-event時間軸はsyndromeより1長くなります。
`include_final_boundary=false`で無効化できます。`round_independent`を選ぶと、faultを累積せず
各roundを独立に測定できます。

## custom CSS code

実際のcode topologyを使う場合はbackendを`custom_css`にし、data-qubit indexのsupportを
指定します。

```json
{
  "schema_version": 2,
  "backend": "custom_css",
  "require_css_commutation": true,
  "x_checks": [[0, 1, 2, 3]],
  "z_checks": [[0, 1, 2, 3]],
  "data_error_model": "pauli_frame",
  "qec_round_duration_ms": 0.1,
  "fault_probability_model": {
    "baseline_rate_per_ms": 0.010005003335835342,
    "radiation_excess_rate_per_ms": 0.5129329438755058,
    "maximum_probability": 0.25
  },
  "pauli_probabilities": {"x": 0.8, "y": 0.1, "z": 0.1},
  "measurement_error_rate_per_ms": 0.010005003335835342,
  "measurement_error_radiation_rate_per_ms": 0.0,
  "allow_static_response_baseline": false,
  "include_final_boundary": true,
  "output": {"include_intermediate_arrays": false}
}
```

`H_X H_Z^T = 0 mod 2`を満たさないcheck定義は拒否されます。現在は入力simulationの26 qubit
すべてをdata qubitとして使うため、別サイズのsurface codeへ適用するには、そのcodeのdata-qubit
座標へresponse probabilityを補間する層が別途必要です。

## 出力schema

shapeの`E,R,Q,Cx,Cz`はevent、round、data qubit、X check、Z checkの数です。

| array | shape | 内容 |
|---|---|---|
| `pauli_faults` | `[E,R,Q]` | `0=I, 1=X, 2=Y, 3=Z` |
| `x_syndromes`, `z_syndromes` | `[E,R,C]` | 観測されたstabilizer syndrome |
| `x_detection_events`, `z_detection_events` | `[E,R+1,C]` | 初期・最終境界を含むsyndrome差分 |
| `x_checks`, `z_checks` | `[C,Q]` | binary parity-check matrix |
| `data_coords`, `x_check_coords`, `z_check_coords` | `[...,2]` | GNN用座標 |
| `time_ms` | `[R]` | QEC round時刻 |
| `detection_time_ms` | `[R+1]` | detection-event時刻 |

既定ではファイルサイズを抑えるため、上記の主要配列だけを返します。
`output.include_intermediate_arrays=true`にすると、`fault_probability`、`response_excess`、
X/Z fault成分、Pauli frame、ideal syndrome、measurement-flip確率と実現値も追加します。
schema version 1の設定では後方互換性のため、中間配列を省略しません。

## 現在の制約

- 既定QEC round長とfault rateは実syndromeデータへ未較正
- CNOT順序、hook error、leakage、reset、ancilla propagationは未実装
- graph proxyは実surface-code topologyではない
- logical observableとdecoderはまだ含まない
- syndrome baselineとdetection-event cluster分布を実データに合わせていない
- 別code distanceへの空間補間は未実装

次の検証段階は、Google surface/repetition-code archiveを用いて通常時のdetection-event density、
空間・時間相関、cluster size、cluster lifetimeを合わせることです。その後にdecoder logical error
rateを評価します。
