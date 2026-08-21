# Syndrome・detection-event生成層

## 現在できること

放射線シミュレータのlatent response probabilityから、各QEC roundのPauli fault、stabilizer
syndrome、時間差分のdetection eventまで生成できます。

処理は次の順序です。

1. RReCSで観測されるrelaxation/error probabilityからpre-event baselineを引く
2. 設定可能なscaleでQEC data-qubit fault probabilityへ変換する
3. faultをX/Y/Zへ割り当てる
4. Pauli frameをround間で更新する
5. CSS parity-check matrixでX/Z stabilizerを測定する
6. stabilizer measurement errorを加える
7. 前roundとの差分からdetection eventを作る

この層は回路レベルのsurface-code simulatorではありません。RReCS応答からPauli faultへの変換は
現象論的で、実syndromeデータによる較正前です。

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

`p_response`をシミュレータの確率、`b_RReCS`をevent前baselineとすると、

```text
excess = max(p_response - b_RReCS, 0)
p_radiation = clip(radiation_excess_scale * excess, 0, 1)
p_fault = 1 - (1 - baseline_probability) * (1 - p_radiation)
```

最後に`maximum_probability`で上限を設定します。`baseline_probability`はQEC roundあたりの
data fault率であり、RReCSの約0.2というbaselineをそのまま使用していません。

既定値の`baseline_probability=0.001`と`radiation_excess_scale=0.05`は、動作を確認するための
初期値です。hardware logical-error rateを予測する較正値ではありません。

## Pauli frameとsyndrome

既定の`data_error_model=pauli_frame`では、round `t`のfaultを前roundのframeへXORします。

```text
X_frame(t) = X_frame(t-1) XOR X_fault(t)
Z_frame(t) = Z_frame(t-1) XOR Z_fault(t)
Z-check syndrome(t) = H_Z X_frame(t) mod 2
X-check syndrome(t) = H_X Z_frame(t) mod 2
detection(t) = syndrome(t) XOR syndrome(t-1)
```

最初のroundの直前はall-zero syndromeと仮定します。`round_independent`を選ぶと、faultを
累積せず各roundを独立に測定できます。

## custom CSS code

実際のcode topologyを使う場合はbackendを`custom_css`にし、data-qubit indexのsupportを
指定します。

```json
{
  "backend": "custom_css",
  "require_css_commutation": true,
  "x_checks": [[0, 1, 2, 3]],
  "z_checks": [[0, 1, 2, 3]],
  "data_error_model": "pauli_frame",
  "fault_probability_model": {
    "baseline_probability": 0.001,
    "radiation_excess_scale": 0.05,
    "maximum_probability": 0.25
  },
  "pauli_probabilities": {"x": 0.8, "y": 0.1, "z": 0.1},
  "measurement_error_probability": 0.001,
  "measurement_error_radiation_scale": 0.0
}
```

`H_X H_Z^T = 0 mod 2`を満たさないcheck定義は拒否されます。現在は入力simulationの26 qubit
すべてをdata qubitとして使うため、別サイズのsurface codeへ適用するには、そのcodeのdata-qubit
座標へresponse probabilityを補間する層が別途必要です。

## 出力schema

shapeの`E,R,Q,Cx,Cz`はevent、round、data qubit、X check、Z checkの数です。

| array | shape | 内容 |
|---|---|---|
| `fault_probability` | `[E,R,Q]` | 変換後のdata fault確率 |
| `pauli_faults` | `[E,R,Q]` | `0=I, 1=X, 2=Y, 3=Z` |
| `x_faults`, `z_faults` | `[E,R,Q]` | PauliのX/Z component |
| `x_data_frame`, `z_data_frame` | `[E,R,Q]` | round後のPauli frame |
| `ideal_x_syndromes` | `[E,R,Cx]` | measurement fault前のX-check結果 |
| `ideal_z_syndromes` | `[E,R,Cz]` | measurement fault前のZ-check結果 |
| `x_syndromes`, `z_syndromes` | `[E,R,C]` | 観測されたstabilizer syndrome |
| `x_detection_events`, `z_detection_events` | `[E,R,C]` | 時間方向のsyndrome差分 |
| `x_checks`, `z_checks` | `[C,Q]` | binary parity-check matrix |
| `data_coords`, `x_check_coords`, `z_check_coords` | `[...,2]` | GNN用座標 |

## 現在の制約

- 各simulator sampleを1 abstract QEC roundとして扱い、実回路のcycle時間へは未較正
- CNOT順序、hook error、leakage、reset、ancilla propagationは未実装
- graph proxyは実surface-code topologyではない
- logical observableとdecoderはまだ含まない
- syndrome baselineとdetection-event cluster分布を実データに合わせていない
- 別code distanceへの空間補間は未実装

次の検証段階は、Google surface/repetition-code archiveを用いて通常時のdetection-event density、
空間・時間相関、cluster size、cluster lifetimeを合わせることです。その後にdecoder logical error
rateを評価します。
