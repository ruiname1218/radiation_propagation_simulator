# Syndrome・detection-event生成層

## 推奨: Stimによる自然な回路パイプライン

`stim_circuit_syndromes.py`を追加しました。これは従来のparity-check計算だけのproxyではなく、
StimのQEC circuitへ物理faultを入れて、実際の回路定義からdetectorを生成します。

```text
放射線eventの5軸
  -> circuit上の各data qubit・ancilla位置で g(t,q) を計算
  -> dx_qp/dt = g - s*x_qp - r*x_qp^2
  -> device/qubit固定のbaseline T1/T2 + event由来の変化
  -> 各QEC round・各qubitの pX, pY, pZ
  -> 実時間を指定した各TICK区間へchannelを分割
  -> Stim circuitへPAULI_CHANNEL_1を注入
  -> reset / Clifford・CNOT / measurement
  -> detector event / logical observable
  -> 任意でPyMatching decoder
```

実行例:

```bash
python3 -m pip install -r requirements.txt
python3 stim_circuit_syndromes.py \
  --profile profiles/generic_qec_qp_ode.json \
  --stim-config stim_surface_code_config.json \
  --n-events 8 \
  --output simulation_stim_surface_code
```

`stim_surface_code_config.json`でcode distance、round数、round時間、qubit pitch、回路noiseを
変更できます。既定はrotated surface codeのdistance 3ですが、Stimが生成できるmemory taskと
任意のdistanceへ変更できます。ODEモデルはStim circuitのactive qubit座標上で直接計算されるため、
Googleの26 qubit配置へ固定されません。Google dataはevent scaleのguideであって、Sycamore固有の
qubit補正やeventごとの答え合わせはこのgeneric profileに含めていません。既定profileは
0.1--0.3 msのevent onset、10%の放射線なしcontrolを生成し、Stim側は2048 round、32 shots/eventです。
この2.048 ms窓はbaseline、onset、peakを含みますが、通常は実質的な回復前に終了します。

回復時間やqubit quarantine時間を調べる場合は、別の50 ms設定を使います。

```bash
python3 stim_circuit_syndromes.py \
  --profile profiles/generic_qec_qp_ode_long_recovery_50ms.json \
  --stim-config stim_surface_code_long_recovery_50ms_config.json \
  --output simulation_stim_long_recovery
```

長時間版は50,000 roundを実用的にするためround境界注入を使います。既定gate-sliced版はround内の
誤り伝播、長時間版は回復時定数の評価用であり、目的を分けて使用します。

主な出力:

| file / array | 内容 |
|---|---|
| `stim_syndrome_events.npz` | ancillaを含むmeasurement record、detector、logical flip、round別T1/T2、pI/pX/pY/pZ、座標とqubit role |
| `stim_template_circuit.stim` | 放射線注入前の監査可能なQEC回路 |
| `stim_first_event_circuit.stim` | 最初のeventのPauli channelを注入した回路 |
| `stim_syndrome_metadata.json` | code、round、qubit/check数、既知の制約 |
| `run_manifest.json` | seed、source/config hash、Git commit/dirty state、依存package version、circuit hash |
| `simulated_events.npz` | 同じlayout上の連続時間QP・T1場と観測値 |
| `true_parameters.csv` | shape、speed、range、epicenter、strengthの生成真値 |

配列shapeは、`measurement_records=[event, shot, circuit measurement]`、
`detector_events=[event, shot, detector]`、
`logical_observable_flips=[event, shot, logical observable]`、
`round_t1_us`とround Pauli確率は`[event, round, active qubit]`です。実際に注入した
`gate_slice_pauli_*`は`[event, round, tick, active qubit]`、区間長は
`gate_slice_duration_ms=[round,tick]`です。

現在はround内の各`TICK`区間へchannelを分割するため、CNOT前後の誤り伝播をround境界注入より自然に
扱います。`gate_schedule.tick_durations_ns`でH、CX、readout/idleを含む区間時間を指定します。
channelは各区間のideal gate momentの後、次の`TICK`またはmeasurement境界の前へ置かれます。
既定の`30,40,40,40,40,30,780 ns`はBaity et al.のgate時間を参考に1 usへ閉じたreference scheduleで、
特定Google hardwareの実測scheduleではありません。対象hardwareが決まったら置換してください。
`radiation_channel.timing="round_boundary"`で旧近似との比較もできます。

decoderを有効化したときの既定は`mode="fixed_circuit"`です。event onset前のT1/T2中央値を含む
baseline circuitからdecoderを一度だけ作り、全eventへ再利用します。onset情報がなければqubitごとの
最大T1/T2をbaseline近似に使います。真のevent別noiseを使う`oracle_event`は
`allow_oracle=true`も明示しないと実行できず、実運用性能ではなくoptimistic upper boundです。
logical error rateを精密に測る場合は、既定32 shotsより十分大きいshot数へ変更してください。

## Fixed hardwareとQEC channel検証

QEC/GNN用の既定profileは、100 us / 200 us / 5 GHzのreference deviceを一度だけ作り、qubit固有の
T1/T2/frequency mapを全eventで共有します。run/event hardware driftは0です。Stim CLIはこの条件を
満たさないprofileを既定で拒否します。複数deviceやdriftを意図的に研究するときだけ
`--allow-varying-hardware`を指定します。

Stimで使用するPTGADは高速ですが、exact amplitude dampingの非unital性を捨てます。次で、同一T1/T2を
使ったexact GAD+dephasingとPTGADを、3-qubitの反復X/Z parity-check上で比較できます。

```bash
python3 qec_channel_validation.py
```

112条件をmeasurement branchの全列挙で比較した現在のscreeningでは、全基準の通過は17.9%だった。
T1=100 usでは75%のcaseが通過した一方、T1<=30 usでは通過caseがなかった。最大detector-distribution
TVはT1=100 usで0.0347、30 usで0.1097、10 usで0.2850だった。これはPTGADが壊れているというより、
ground/excited stateに非対称なrelaxationを対称Pauli errorへ変える近似限界を示す。したがって強いburstの
syndromeはstress-test dataとして使用し、exact hardware predictionとは呼ばない。各Stim出力metadataには
minimum/median T1、50/30 us未満の割合、warning、検証reportへの参照を保存する。

- [数値表と解釈](qec_channel_validation/REPORT_JA.md)
- [検証図](qec_channel_validation/qec_channel_validation.png)

QP generationをsampled target peakへ事後調整するGoogle profileは、回路CLIでは既定で拒否します。
現象論的stress testとして意図的に使用する場合だけ`--allow-peak-matched-qp`を指定してください。
この場合も絶対的なQP密度・T1較正の検証には使用できません。

QP由来channelにはbaseline T1/T2も含まれます。そのため非zeroのStim depolarizing noiseを使う場合、
`noise_accounting.depolarizing_channels_exclude_t1_t2=true`を明示しない設定は拒否します。Stim値には
T1/T2を除いたresidual control errorだけを指定してください。measurement/reset faultは別成分です。

保存名`qp_generation_rate_per_us`は互換性のため維持していますが、内容はqubit座標ごとの局所的な
QP-generation density proxyです。qubit方向へ合計して入射エネルギーとして解釈してはいけません。
粒子energy、dose、材料・chip形状を比較するには、電極体積と変換効率を含む別transport backendが必要です。

QP dephasingとfrequency shiftは標準profileでは無効です。実験branchは
`generic_qec_qp_ode_phase_experimental.json`と`stim_surface_code_phase_experimental_config.json`を
組み合わせます。frequency shiftは準静的coherent errorですが、Stimでは任意角度回転を直接扱えないため、
各sliceで明示的なPauli twirl近似を使用します。これは高速stress test用であり、正確なcoherent回路計算では
ありません。小規模density-matrix計算との比較なしに定量的phase-error精度を主張してはいけません。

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

以下で説明する`generate_syndromes.py`は高速な代数proxyです。上記の
`stim_circuit_syndromes.py`が新しい回路レベル経路です。proxyの`response_excess`変換は現象論的で、
`t1_pauli`は物理式に基づきますが、Googleの実syndromeデータによるQP parameter、pure dephasing、
circuit timingの較正前です。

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

## 代数proxyの制約

- 既定QEC round長とfault rateは実syndromeデータへ未較正
- CNOT順序、hook error、leakage、reset、ancilla propagationは未実装
- graph proxyは実surface-code topologyではない
- logical observableとdecoderはまだ含まない
- syndrome baselineとdetection-event cluster分布を実データに合わせていない
- 別code distanceへの空間補間は未実装

次の検証段階は、Google surface/repetition-code archiveを用いて通常時のdetection-event density、
空間・時間相関、cluster size、cluster lifetimeを合わせることです。その後にdecoder logical error
rateを評価します。
