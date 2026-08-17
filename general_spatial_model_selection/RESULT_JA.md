# 汎用性を優先した空間モデル改善 v2

## 結論

選ばれた改善は、MAINに合わせてbetaやhaloを追加することではなく、**FASTの空間・wavefront層を
固定し、装置観測条件を別の階層として組み合わせる統合モデル**だった。

```text
latent spatial event (FAST)
  epicenter / wavefront / speed / lambda / beta / source mixture
                         |
                         v
device observation hierarchy (MAIN calibration only)
  run baseline / event baseline / peak / decay covariance
                         |
                         v
Bernoulli qubit observations
```

MAIN calibration 206イベント・58記録だけで、元記録単位5-fold CVを行った。3個の共通乱数seed、
各seed 256 simulationsを使い、9候補からone-standard-error ruleで最も単純な候補を選択した。
test 53イベントは選択・評価に使っていない。

## 選択されたモデル

`unified_observation`

- FASTのballistic sharp wavefrontを維持
- FASTのsingle/two-source、reflection、circular/elliptical混合を維持
- beta、lambda、空間residualの範囲を変更しない
- MAIN calibrationからrun/event baseline階層を追加
- baseline、peak、decayのjoint transformed covarianceを追加
- 記録内event数は実イベント数リストを保存せず、平均だけを使うshifted-Poissonで生成

`broad_beta`、`core_halo`、`wider spatial residual`はcalibration CVで採用されなかった。実データに
見えるheavy tailへ直接合わせる変更を採用しなかったことで、不要な複雑化と過学習を避けた。

## Calibration-only grouped CV

| モデル | CV score（低いほど良い） | map coverage | pairwise coverage |
|---|---:|---:|---:|
| frozen FAST | 2.2656 | 63.6% | 73.3% |
| unified observation | 1.8892 | 99.5% | 99.0% |

複合CV scoreは16.6%改善した。選択はイベントwindow単位ではなく、元の60秒記録単位で分離した
foldで行ったため、同じrunのbaselineや装置状態がfold間へ漏れない。

## Validation 56イベント

| 指標 | frozen FAST | 改善モデル | 変化 |
|---|---:|---:|---:|
| map coverage | 67.9% | 100.0% | +32.1ポイント |
| pairwise coverage | 75.0% | 100.0% | +25.0ポイント |
| map nearest RMSE | 0.02334 | 0.02346 | 0.5%悪化 |
| pairwise nearest RMSE | 0.000451 | 0.000403 | 10.6%改善 |
| map median outlier percentile | 89.1 | 55.8 | 50へ接近 |
| pairwise median outlier percentile | 77.6 | 47.5 | 50へ接近 |

coverageだけで見ると分布を広げただけでも改善できる。しかし今回はpairwise nearest RMSEも改善し、
outlier percentile中央値が期待される50付近へ移った。量子ビット位置を保持したmapのnearest RMSEは
0.5%悪化しており、個別eventの最も近い空間mapまで全面的に改善したとは言えない。

## 過学習・特化を避ける仕組み

- MAIN testを使わない
- calibrationを元記録単位で5-fold分割
- 全候補へ共通の3乱数seedを使用
- 最良scoreだけでなくone-SE ruleで単純なモデルを選択
- qubit固有の補正値を保存しない
- 実event mapやepicenterを保存しない
- 実記録ごとのevent数リストを保存しない
- device依存値をprofileへ分離し、生成エンジンの構造と分離

この意味で、改善したのはGoogleの各量子ビットを暗記する部分ではなく、潜在伝播と観測条件を
分離するモデル構造である。別layoutでも同じ構造を利用できるが、profileのbaseline・peak・decay
統計は装置ごとに較正する必要がある。

## 残る制限

- FAST空間層自体は3実イベントを元に設計されている
- validationは開発中に確認済みでblind final testではない
- MAIN 100マイクロ秒データでは高速wavefront speedを検証できない
- 別の超伝導deviceでの外部検証は未実施
- 量子ビット配置は現在もGoogle 26座標がCLI既定値
- syndrome observation layerは後から実装されたが、実syndromeへの較正は未実施
- map nearest RMSEはわずかに悪化している

したがって「一般化が証明された」のではなく、**Google内部で過学習を抑えた改善が確認され、別device
評価へ進める状態になった**という判定である。

## 出力

- `profiles/google_general_spatial_v2.json`: 採用profile
- `general_spatial_model_selection.png`: CVとvalidation比較
- `calibration_group_cv.csv`: fold別結果
- `calibration_cv_summary.csv`: 候補比較
- `validation_comparison.csv`: validation結果
- `report.json`: 機械可読レポート

## 再現方法

```bash
MPLBACKEND=Agg python3 improve_general_spatial_model.py
python3 simulate_events.py --profile profiles/google_general_spatial_v2.json \
  --n-events 256 --seed 20260816 --output simulation_general_spatial_v2
```
