# 放射線イベント・シミュレータ

## 目的

このシミュレータは、Patelの5軸を独立に変化させながら、Google FASTデータと
同じ `event x time x 26 qubit` の0/1 error観測を生成します。これは測定された
qubit error responseの現象論的モデルであり、微視的なphonon輸送計算ではありません。

## 5軸との対応

| 軸 | 設定・実装 |
|---|---|
| Shape | `initial_beta`, `late_beta`, circular/elliptical、axis ratio、方向 |
| Speed | ballistic speed、diffusion coefficient、wavefront幅、arrival jitter |
| Maximum distance | 初期・最大lambda、最大距離、cutoff幅 |
| Epicenter | chip内部、edge、観測領域外の連続座標 |
| Strength | 最大振幅、rise time、peak time、decay time |

追加で、qubit別background、感度差、baseline drift、missing qubitを扱います。汎用エンジンと
装置固有設定は分離され、`profiles/generic.json`、`profiles/google_fast.json`、
`profiles/legacy_smooth.json`を切り替えられます。

各qubitのイベント確率は概略として

```text
event_probability = A(t)
                  * wavefront(t, distance)
                  * exp(-(distance / lambda(t)) ** beta(t))
                  * distance_cutoff
                  * qubit_sensitivity
                  * exp(spatiotemporal_residual)
```

`A(t)`は発生直後のprompt成分と、その後の緩やかなriseを組み合わせます。固定device感度と
eventごとの感度は階層化し、spatiotemporal residualは物理座標間距離から作るGaussian
processです。Google固有の26個の補正値をモデル本体へ埋め込んではいません。

wavefront拡張ではsingle/two-source、境界image-source reflection、local arrival-time jitterを
扱います。ballisticは`ballistic_speed_m_per_s`、diffusiveは
`diffusion_coefficient_mm2_per_ms`を使い、異なる物理量を同じspeed変数へ入れません。

で、backgroundとは確率を超えない形
`p = 1 - (1 - p_background) * (1 - p_event)` で結合します。

## 実行方法

デフォルトでは32イベントを生成します。

```bash
python3 simulate_events.py
MPLBACKEND=Agg python3 validate_simulator.py
```

イベント数と乱数seedは上書きできます。

```bash
python3 simulate_events.py --n-events 100 --seed 123 --output simulation_100
MPLBACKEND=Agg python3 validate_simulator.py --simulation simulation_100
```

device profileを明示する場合:

```bash
python3 simulate_events.py --profile profiles/google_fast.json \
  --n-events 256 --seed 20260814 --output simulation_enhanced_v2
```

FAST wavefront stress-test用profile:

```bash
python3 simulate_events.py --profile profiles/google_fast_wavefront.json \
  --n-events 256 --seed 20260815 --output simulation_fast_wavefront
```

パラメータ範囲は `simulator_config.json` で変更します。再現性のため、実際に使用した
設定は出力先の `resolved_config.json` に保存されます。

## 出力

- `simulated_events.npz`
  - `observations`: `uint8[event, time, qubit]`。1がerror
  - `time_ms`: event onsetを0 msとした時刻
  - `coords`: qubitの(row, column)座標。pitchは約1 mm
  - `baselines`: 生成に使用したqubit別background probability
- `true_parameters.csv`: 各イベントの5軸の真値
- `parameter_recovery.csv`: 観測から再推定した値と真値の誤差
- `recovery_summary.csv`: epicenter領域別の推定性能
- `real_data_comparison.csv`: 実FASTイベントとsimulationの統計比較
- `simulator_validation.png`: parameter recoveryとposterior-predictive check
- `simulated_event_examples.png`: 生成例の時系列・空間snapshot。水色のxが真のepicenter

## 現在のvalidation結果（改良版）

seed 20260814の32イベントでは、FAST実データの次の値がすべてsimulationの5--95%
範囲内に入りました。

- baseline simultaneous errors
- 300 us平均peak errors
- rise-to-peak time
- 初期・後期のbeta
- 初期・後期のlambda

FAST 3件の同一評価条件では、旧版に比べ、実データに最も近いsimulationの平均RMSEは時間特徴で31.2%、
空間excessで16.1%、結合特徴で16.2%低下しました。時間特徴は実イベント3/3がsimulation
95%範囲内でした。3-fold leave-one-event-outでは、時間3/3、空間2/3が95%範囲内でした。

その後、MAIN長期記録から強い実イベント315件を追加しました。再調整なしの時間波形評価では
raw 11/315、正規化shape 6/315だけがsimulation 95%範囲内でした。したがって、FASTへのfitは
改善しましたが、長期記録への一般化は不十分です。詳細は `SIMULATOR_FIDELITY_REPORT_JA.md` と
`REAL_EVENT_BANK_REPORT_JA.md` を参照してください。

epicenter推定では、joint maximum-likelihoodの中央値誤差はchip内部0.61 mm、edge
0.90 mm、外部2.30 mmでした。weighted centroidはそれぞれ1.72、2.21、3.65 mmで、
特に境界・外部sourceで内側へ偏ります。speed回復の平均絶対誤差は概ね2--11 m/sで、
epicenterより識別が難しい結果です。

## テスト

```bash
python3 -m unittest -v test_simulator.py
```

乱数seedの再現性、FAST互換shape、確率範囲、イベント前background、楕円距離の円形極限を
確認します。

モデル比較とevent-level交差検証:

```bash
python3 compare_fidelity_versions.py
python3 cross_validate_simulator.py --events-per-candidate 48
```

追加MAIN実イベントの抽出と外部評価:

```bash
python3 extract_main_event_windows.py
MPLBACKEND=Agg python3 evaluate_main_event_bank.py
```

MAIN用階層profileの推定とgrouped test比較:

```bash
python3 calibrate_main_temporal_profile.py
python3 simulate_events.py --profile profiles/google_main_calibrated.json \
  --n-events 1024 --seed 20260815 --output simulation_main_hierarchical
python3 compare_main_temporal_models.py
```

最終testではraw coverage 53/53、正規化shape coverage 51/53、正規化shape nearest RMSEは
旧版から14.6%改善しました。ただしraw nearest RMSEは4.4%、peak分布距離は悪化しています。
詳細は `MAIN_HIERARCHICAL_RESULT_JA.md` を参照してください。

FAST wavefrontの32候補を5-seed LOEOで比較すると、sharp frontとballisticが15/15で選択され、
arrival shapeと見かけspeedは15/15が95%範囲内、rise widthは10/15が範囲内でした。source数、
reflection、circular/ellipticalは安定して識別できません。詳細は
`WAVEFRONT_SIMULATOR_REPORT_JA.md` を参照してください。

## 重要な制約

- calibrationに使える高時間分解能イベントは3個だけです。
- 見かけ速度はphonon group velocityではありません。
- 現在は単一sourceです。複数sourceは次の拡張です。
- 生成モデルと推定モデルが近いため、MLE評価は有利です。最終評価では未使用の実データや
  deliberately misspecifiedな形状が必要です。
- GNNを訓練するときは、同一parameter seedや近似複製をtrain/testに跨がせないでください。
