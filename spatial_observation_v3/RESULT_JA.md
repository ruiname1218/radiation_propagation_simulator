# Google MAIN 空間精度改善 v3

## 結論

空間モデルを改善した。採用したのは、FASTから得た伝播モデルを変更せず、Google MAINの
観測条件を表す低次元の空間観測層を追加する方式である。

```text
FAST latent propagation（固定）
  epicenter / wavefront / speed / lambda / beta / source
                         |
                         v
MAIN spatial observation layer（今回追加）
  25--55% common-mode response + 5係数 smooth device field
                         |
                         v
Bernoulli 0/1 qubit errors
```

最終profileは `profiles/google_general_spatial_v3.json`。

このprofileは、27個のMAIN測定channelのうちzero-based channel 26を座標不明の追加channelとして
除外する仮定に依存する。追加channelのidentityは公開資料に明記されていないため、この対応は
`--excluded-main-channel`で変更可能にしている。

## 何を追加したか

### 1. Common-mode spatial response

局所的な空間応答 `local_response` と、その時刻のchip平均応答を混合する。

```text
observed_spatial_response
  = (1 - g) * local_response + g * chip_mean_response

g = 0.25 -- 0.55
```

これはMAINで観測される、FASTモデルより広い影響範囲を表す。時刻ごとのchip平均は保存されるため、
イベント強度そのものを人工的に増やす補正ではない。

### 2. Smooth device response

Google chipで記録をまたいで繰り返し現れる滑らかな位置依存を、標準化座標 `x, y` の二次式で表す。

```text
log sensitivity(x,y)
  = c1*x + c2*y + c3*(x^2-1) + c4*(y^2-1) + c5*x*y
```

自由パラメータは5個だけである。26 qubitそれぞれに独立した補正値を割り当てていないため、実mapの
丸暗記を避けている。

## データ分離

- model selection: MAIN calibration 206イベント、58記録
- grouped CV: 元の60秒記録単位の5-fold
- development validation: 56イベント
- test: 53イベントは今回使用も評価もしていない
- FASTのwavefront、speed、source、lambda、beta priorは固定

候補選択にはnearest simulationを使用せず、空間分布全体のenergy distance、平均map RMSE、影響半径、
異方性を使用した。

## Validation結果

| 空間指標（低いほど良い） | v2 | v3 | 改善率 |
|---|---:|---:|---:|
| map energy distance | 1.6156 | 1.3275 | 17.8% |
| pairwise energy distance | 0.5167 | 0.2479 | 52.0% |
| mean map RMSE | 0.009794 | 0.009035 | 7.7% |
| radius W1 distance (mm) | 0.2315 | 0.1128 | 51.3% |
| anisotropy W1 distance | 0.1549 | 0.0833 | 46.2% |

従来と同じnearest-simulation指標も補助的に確認した。

| 指標 | v2 | v3 | 結果 |
|---|---:|---:|---:|
| map nearest RMSE | 0.023321 | 0.023147 | 0.7%改善 |
| pairwise nearest RMSE | 0.000372 | 0.000364 | 2.2%改善 |
| map 95% coverage | 100% | 100% | 維持 |
| pairwise 95% coverage | 100% | 100% | 維持 |

分布指標が大きく改善し、nearest RMSEも小さいながら悪化せず改善した。したがって、単にsimulation
分布を広げてcoverageだけを上げた結果ではない。

## 時間モデルへの影響

共通区間 -20--10 msのpopulation mean temporal RMSEは、v2の0.08992からv3の0.08952となった。
実質的に維持され、少なくともこのvalidation sanity checkでは空間改善による時間精度の悪化はない。

## 何が改善し、何がまだ難しいか

改善したもの:

- Google MAINの空間分布全体
- qubit間の局所構造
- 影響半径
- 異方性
- 平均的なqubit位置依存

まだ高精度とは言えないもの:

- 個々の実イベントをqubit単位で完全に再現すること
- MAINの100 us samplingから高速wavefront速度を再推定すること
- 3件しかないFASTイベントによるwavefront外部検証
- 新しいblind testによる最終確認

このv3は、Googleデータに似た空間統計を持つGNN訓練・stress-testデータの生成にはv2より適している。
ただし、特定の実イベントを忠実に再演するシミュレータではない。

## 再現方法

```bash
MPLBACKEND=Agg python3 calibrate_spatial_observation_v3.py
python3 simulate_events.py --profile profiles/google_general_spatial_v3.json \
  --n-events 256 --seed 20260818 --output simulation_general_spatial_v3
python3 -m unittest -v test_simulator.py test_real_event_bank.py
```

## 出力

- `spatial_observation_v3.png`: CVとvalidation比較図
- `calibration_group_cv.csv`: fold別候補比較
- `calibration_cv_summary.csv`: 候補の平均結果
- `fold_coefficients.csv`: foldごとの5係数
- `validation_comparison.csv`: distribution-level validation
- `validation_nearest_metrics.csv`: 従来nearest指標
- `validation_temporal_sanity.csv`: 時間profile sanity check
- `report.json`: 機械可読レポート
