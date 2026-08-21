# MAIN階層時間モデルの実装・未使用test評価

## 結論

315件のMAIN実イベントを元dataset単位で分割し、calibration 206 eventsだけから階層時間profileを
推定しました。validation 56 eventsと最終test 53 eventsの値はprofile推定に使っていません。

改良モデルは、**実イベントの分布範囲と正規化時間shapeを大幅に改善しました**。一方、raw波形の
nearest RMSEはわずかに悪化し、testのpeak中央値にもずれが残ります。「全面的に高精度になった」
のではなく、旧モデルの過度に狭い分布を修正した結果です。

## データ分割

| split | 割当dataset数 | イベントを含むdataset数 | events |
|---|---:|---:|---:|
| calibration | 60 | 58 | 206 |
| validation | 15 | 15 | 56 |
| test | 16 | 14 | 53 |

同じ60秒recordingのイベントが複数splitへ入らないgroup splitです。

## 実装

- runごとに共有するbaseline latent variable
- run内eventごとのbaseline variation
- transformed `(baseline, peak, decay)` のjoint covariance
- baselineを条件としたpeakとdecayのsampling
- eventの平均peak fractionを目標値へ合わせる振幅scale
- FAST用profileとMAIN用profileの分離

個々のtest eventやqubit値は保存せず、calibration populationの平均・共分散だけをprofileに
保存しています。

## 同数256 simulationsでの公平な最終test比較

| 指標 | 旧FAST profile | 階層MAIN profile |
|---|---:|---:|
| raw時間波形の95% coverage | 2/53（3.8%） | 53/53（100%） |
| 正規化shapeの95% coverage | 2/53（3.8%） | 53/53（100%） |
| raw nearest RMSE | 0.0354 | 0.0381（7.6%悪化） |
| 正規化shape nearest RMSE | 0.1732 | 0.1492（13.8%改善） |

coverageだけを広げることでも95%範囲内にはできるため、RMSEを併記しています。raw RMSEは旧版が
平均curveへ偶然近かったため少し悪化しましたが、正規化shapeでは改善しています。

## test scalar分布

| 指標 | 実中央値 | 旧simulation中央値 | 新simulation中央値 | Wasserstein距離 旧→新 |
|---|---:|---:|---:|---:|
| baseline error fraction | 0.223 | 0.120 | 0.237 | 0.1115 → 0.0131 |
| 0--5 ms peak fraction | 0.444 | 0.510 | 0.587 | 0.0556 → 0.0819 |
| decay tau (0--40 ms fit) | 17.59 ms | 25.46 ms | 15.65 ms | 9.03 → 10.61 |

baseline分布は大幅改善しました。testのpeak分布はcalibration/validationより弱いイベントが多く、
peak距離とdecay距離はともに悪化しました。ただしpeakのsimulation 5--95%範囲には旧版71.7%に
対し新モデル90.6%が入りました。peak正規化は最終確率curve全体に対して行う修正後の結果です。

## 判定

- MAINのrun間・event間の多様性: 改善
- baseline generalization: 合格
- normalized temporal shape: 暫定合格
- decay distribution: coverageは広いがdistanceは悪化、継続課題
- peak distribution: coverage改善、中心位置は未改善
- spatial shape・wavefront・speed: このMAIN評価の対象外

最終testは今回一度評価したため、今後この結果を見て追加調整する場合は、同じ53 eventsを再び
「完全未使用test」とは呼べません。次の最終検証には新規イベントまたは別recordingが必要です。

## 再現方法

```bash
python3 calibrate_main_temporal_profile.py
python3 simulate_events.py --profile profiles/google_main_calibrated.json \
  --n-events 1024 --seed 20260815 --output simulation_main_hierarchical
python3 compare_main_temporal_models.py
```

主要出力:

- `profiles/google_main_calibrated.json`
- `real_event_bank/main_dataset_split.csv`
- `real_event_bank/main_temporal_features.csv`
- `main_model_comparison/fidelity_summary.csv`
- `main_model_comparison/scalar_comparison.csv`
- `main_model_comparison/main_model_comparison.png`
