# FAST空間モデルからMAINへのゼロショット転用

## 結論

`profiles/google_fast_wavefront.json` の空間モデルをMAINに合わせて再fitせず、100マイクロ秒観測へ
変換して評価した。MAINの座標が公開されている先頭26チャンネルを使用し、座標不明の27番目は
除外した。

未使用test記録53イベントでは、量子ビット位置を保持した正規化空間mapは26/53（49.1%）、
epicenterに依存しにくい距離別pairwise構造は35/53（66.0%）だけがFAST simulationの95%範囲内
だった。正しい生成分布なら期待される95% coverageより有意に低く、FAST空間profileをそのまま
MAIN全体の生成分布として使う仮説は棄却される。

一方、空間rangeと異方性の中央値は近い。したがって空間モデルが完全に無関係なのではなく、
大まかな広がりは再現するが、イベントごとの局所patternとheavy tailの分布が不足している。

## カンニングを避けるために固定したもの

- stretched-exponential空間kernel
- lambdaとbetaの時間発展
- ballistic speedとfront width
- single/two-source混合
- 境界reflection混合
- elliptical/circular geometry
- 空間残差の分布
- epicenter prior

MAINに合わせて変更したのは観測条件だけである。

- samplingを100マイクロ秒に変更
- 実データとsimulationを1 ms平滑化peakへ整列
- 各イベントの発生前baselineを除去
- strength差を除くためpositive excess mapを総和1へ正規化
- 座標不明の27番目のMAINチャンネルを除外

## 未使用test記録の主要結果

| 特徴 | 95%範囲内 | coverage | mean nearest RMSE | 95%期待に対するp値 |
|---|---:|---:|---:|---:|
| 位置を保持した空間map | 26/53 | 49.1% | 0.02548 | 2.0e-21 |
| 距離別pairwise構造 | 35/53 | 66.0% | 0.000567 | 4.5e-11 |

`pairwise_structure`の方が良いことから、近いqubitが似た応答を示すという局所平滑性はある程度
転用できる。しかし、特定のqubit位置まで含むevent mapは約半数しかsimulation分布に入らない。

## 空間descriptor

| test中央値 | MAIN | FAST simulation | 解釈 |
|---|---:|---:|---|
| early lambda | 5.08 mm | 5.77 mm | simulationが13.6%広い |
| early beta | 0.90 | 1.86 | MAINの方がheavy tail |
| 0--0.5 ms effective radius | 2.44 mm | 2.34 mm | simulationが4.4%狭い |
| 0--0.5 ms anisotropy | 2.33 | 2.24 | 中央値は近い |

lambda fitは20 mmの上限へ達するeventが両群にあり、単独で強く解釈してはいけない。beta、lambda、
epicenter、amplitudeにはtrade-offがある。mapとpairwise評価を主要判定に使う。

## 判定

- FAST空間モデルの完全なゼロショット転用: **不合格**
- 空間rangeのオーダー: **概ね一致**
- 異方性の中央値: **概ね一致**
- qubitごとの局所空間pattern: **不足**
- centroid-freeな距離構造: **部分一致**
- wavefront speed: **この100マイクロ秒評価では判定不能**

この結果を見た時点でMAIN test 53イベントは空間方向にも未使用testではなくなった。次の改善では
calibration 206イベントだけを使い、validation 56イベントでモデル選択する。最終的な主張には
新しいGoogle記録または別deviceが必要である。

## 再現方法

```bash
MPLBACKEND=Agg python3 evaluate_fast_spatial_on_main.py
```

主要出力:

- `main_spatial_zero_shot.png`
- `fidelity_summary.csv`
- `event_level_fidelity.csv`
- `descriptor_comparison.csv`
- `spatial_features.npz`
- `report.json`
