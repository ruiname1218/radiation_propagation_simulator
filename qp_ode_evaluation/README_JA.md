# QP-ODE backend 評価図

## 図

- [英語版 PNG](qp_ode_evaluation_en.png)
- [日本語版 PNG](qp_ode_evaluation_ja.png)
- [英語版 SVG](qp_ode_evaluation_en.svg)
- [日本語版 SVG](qp_ode_evaluation_ja.svg)

## 各panel

- A: 未使用Google MAIN eventの絶対応答とsimulation分布
- B: baselineとevent強度を除いて比較した減衰shape
- C: 1 event内の `g(t) -> x_qp(t) -> T1低下 -> error確率`
- D: 未使用eventがsimulation 95%範囲へ入った割合
- E: 実eventに最も近いsimulation eventとのRMSE
- F: peakとdecay-timeの実分布・simulation分布間のWasserstein距離

## 結論

ODE backendは絶対応答では従来のempirical backendに近いですが、現状では改善していません。

- test raw coverage: empirical 50/53、ODE 49/53
- test normalized-shape coverage: 両方48/53
- test raw nearest RMSE: empirical 0.0361、ODE 0.0365
- test shape nearest RMSE: empirical 0.1470、ODE 0.1510
- decay-time Wasserstein distance: empirical 2.00、ODE 4.95

したがって、ODE backendはQP密度、T1、Pauli channelへ接続できる物理検討用backendとして有用ですが、
Google data生成の推奨defaultへ置き換える段階ではありません。

## 評価上の注意

- aggregate指標は既存の各256 simulationによる比較を使用しています。
- A-Cの表示用曲線は、53 real test eventsと64 matched-seed simulationsです。
- test splitは過去の開発で閲覧済みですが、QP parameter tuningには使用していません。
- QP parameter、measurement exposure、Google観測値へのmappingは未較正です。
- coverageは分布を広げても上がるため、nearest RMSEと同時に解釈します。

## 再生成

```bash
python3 make_qp_ode_evaluation_figure.py --language en
python3 make_qp_ode_evaluation_figure.py --language ja
```
