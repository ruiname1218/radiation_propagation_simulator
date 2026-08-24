# QP ODE backend 初期評価

## 評価条件

- empirical: `profiles/google_general_spatial_v5.json`
- QP ODE: `profiles/google_general_spatial_v5_qp_ode.json`
- 各256 simulation events
- seed: `20260825`
- MAINの記録ファイル単位calibration/validation/test split
- QP parameter専用の独立乱数streamを使用し、両backendでepicenter、baseline、strength、空間変動を一致
- QP ODE parameterはGoogleデータへ追加調整していない初期文献範囲

比較用test splitは過去の開発ですでに閲覧済みであり、新しい完全blind testではありません。この比較結果を
使ったtest tuningは行っていません。

## Validation結果（56 real events）

| 指標 | empirical | QP ODE | 判断 |
|---|---:|---:|---|
| raw 95% coverage | 53/56 | 53/56 | 同じ |
| raw mean nearest RMSE | 0.036772 | 0.037475 | QPが1.9%悪化 |
| normalized-shape 95% coverage | 53/56 | 52/56 | QPが1 event悪化 |
| normalized-shape mean nearest RMSE | 0.128423 | 0.133724 | QPが4.1%悪化 |
| peak Wasserstein distance | 0.013726 | 0.012478 | QPが9.1%改善 |
| decay-time Wasserstein distance | 2.081765 | 3.730032 | QPが悪化 |

## 既閲覧Test結果（53 real events）

| 指標 | empirical | QP ODE | 判断 |
|---|---:|---:|---|
| raw 95% coverage | 50/53 | 49/53 | QPが1 event悪化 |
| raw mean nearest RMSE | 0.036051 | 0.036508 | QPが1.3%悪化 |
| normalized-shape 95% coverage | 48/53 | 48/53 | 同じ |
| normalized-shape mean nearest RMSE | 0.147041 | 0.151046 | QPが2.7%悪化 |
| peak Wasserstein distance | 0.058541 | 0.063733 | QPが悪化 |
| decay-time Wasserstein distance | 2.003596 | 4.946453 | QPが悪化 |

## 解釈

実装は安定して動作し、peak scaleをQP generation側で調整できています。しかし、論文由来の初期QP範囲を
追加しただけでは、Google MAINの時間shape精度は上がりませんでした。特に`decay_time_ms`をphonon source
lifetimeとして再解釈したことと、`s`によるlocal trappingを組み合わせた結果、実データのevent間decay分布を
empirical modelほど再現できていません。

したがって現時点の位置づけは次です。

```text
empirical backend:
  Googleデータ生成の推奨default

QP ODE backend:
  x_qp/T1/PTGAD接続、物理ablation、将来のG4CMP surrogate用experimental backend
```

## 次の較正を行う場合

testは使わず、calibration内grouped CVとvalidationだけで次を同定します。

1. source lifetimeと既存response decayを分離する
2. `s`をevent自由parameterにせずdevice/run階層で推定する
3. `r`はGoogleデータから識別しにくいため文献priorへ固定する
4. RReCSの実際のwait time/SPAMを使って`x_qp -> observation`を較正する
5. validationでempiricalより改善した候補だけを将来の新しいtestへ固定する

初期評価の結論は「物理層の実装には成功したが、Google再現精度の改善はまだない」です。
