# QP ODE temporal backend

## 目的

既存のGoogle較正済み空間・wavefront生成を残し、時間応答をquasiparticle（QP）の
生成・trapping・recombinationから生成できる選択式backendです。

```text
既存のspatial/wavefront model
  -> qubit別QP生成率 g_i(t)
  -> dx_i/dt = -r*x_i^2 - s*x_i + g_i(t)
  -> QP density x_i(t)
  -> T1_i(t)
  -> radiation response probability
```

既定profileは従来どおり`empirical`です。既存のvalidation結果は変更されません。

## 実行

```bash
python3 simulate_events.py \
  --profile profiles/google_general_spatial_v5_qp_ode.json \
  --n-events 32 --seed 20260825 \
  --output simulation_qp_ode
```

このprofileは`base_profile`機能で`google_general_spatial_v5.json`を継承します。

## モデル

各qubitで独立なlocal QP densityを解きます。

```text
dx_qp/dt = -r*x_qp^2 - s*x_qp + g(t)
```

- `g(t)`: 既存のsource強度、wavefront、stretched-exponential空間profile、qubit感度から作るQP生成率proxy
- `s`: QP trapping rate (`1/us`)
- `r`: normalized QP densityに対するrecombination rate (`1/us`)

粗いMAIN時間刻みでもforward Eulerが発散しないよう、各区間で`g(t)`を一定としたRiccati方程式の
解析解で更新します。時間入力はms、QP rateは`1/us`なので境界で明示的に単位変換します。

QPによる追加relaxation rateは、Al gapとqubit周波数から計算します。

```text
Delta_Gamma1
  = (x_qp/pi) * sqrt(2*omega_01*Delta_Al/hbar)

1/T1(t) = 1/T1_baseline + Delta_Gamma1(t)

p_radiation(t)
  = 1 - exp(-Delta_Gamma1(t)*measurement_exposure)
```

最後に既存のdrifting baselineと独立確率として結合します。

```text
p_observed = 1 - (1 - p_baseline)*(1 - p_radiation)
```

## 保存配列

`output.save_physics_diagnostics=true`では`simulated_events.npz`に次を追加します。

| array | shape | 内容 |
|---|---|---|
| `qp_generation_rate_per_us` | `[event,time,qubit]` | QP生成率`g_i(t)` |
| `x_qp` | `[event,time,qubit]` | normalized QP density |
| `delta_gamma1_per_us` | `[event,time,qubit]` | QPによる追加relaxation rate |
| `t1_us` | `[event,time,qubit]` | baselineを含むeffective T1 |
| `radiation_probability` | `[event,time,qubit]` | baselineを含まない放射線response確率 |

`true_parameters.csv`にはeventごとの`r`、`s`、generation scale、peak QP density、minimum T1、
最終generation scaleも記録します。

## target peakとの関係

Google MAINの既存hierarchical profileがsampleするtarget peakを使う場合、最終responseを後から
掛け算するのではなく、QP generation rateのscaleをbisectionで調整します。そのため保存される
`x_qp`、`T1`、response probabilityは互いに整合します。

## 重要な制約

- `g_i(t)`はG4CMP出力ではなく、既存のphenomenological spatial/wavefront modelを物理量へ橋渡ししたproxy
- profileのQP parameter rangeは文献を基にした初期範囲で、GoogleのQP測定へ未較正
- `measurement_exposure_us`とRReCS observationの対応は未較正
- qubit電極ごとのlocal ODEであり、ground-plane内のQP diffusionは含まない
- 初期の同数比較ではempirical backendよりGoogle MAIN時間shape精度は改善していない

したがって、このbackendは物理的解釈、T1/PTGAD/syndrome接続、ablation用です。標準backendへ
採用するには、testを使わず再較正し、将来の新しい未使用testで評価する必要があります。初期比較は
[QP_ODE_VALIDATION_JA.md](QP_ODE_VALIDATION_JA.md)を参照してください。

## T1/T2 Pauli syndrome接続

`syndrome_t1_pauli_config.json`を使うと、保存した`T1_i(t)`と設定したpure dephasing timeから
Pauli-twirled X/Y/Z確率を各QEC roundで計算し、既存のCSS syndrome層へ渡します。

```bash
python3 simulate_events.py \
  --profile profiles/google_general_spatial_v5_qp_ode.json \
  --n-events 4 --seed 20260825 \
  --syndrome-config syndrome_t1_pauli_config.json \
  --syndrome-seed 41 \
  --output simulation_t1_syndromes
```

この接続はG4CMPを必要としません。現在のGoogle較正済みspatial/wavefront driveを`g_i(t)`として
使います。Pauli twirlingはamplitude dampingの非unital成分と有限温度の上向き遷移biasを捨てるため、
回路レベルの定量予測には追加較正が必要です。詳細は[SYNDROME_README_JA.md](SYNDROME_README_JA.md)を
参照してください。
