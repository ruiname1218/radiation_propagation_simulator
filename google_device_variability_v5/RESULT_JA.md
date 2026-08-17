# Google MAIN 空間精度改善 v5

## 結論

Google MAIN用の推奨profileをv5へ更新した。

```text
v3:
  smooth calibrated Google device field
  + large random device field (log SD = 0.22)

v5:
  smooth calibrated Google device field
  + small random device field (log SD = 0.05)
```

同じGoogle deviceの記録を生成する目的に対して、simulationを実行するたびに大きく異なるdevice fieldを
重ねることは過剰だった。MAIN calibrationだけの記録単位CVでは0.05が選ばれた。

## 低ランク空間モデルを採用しなかった理由

MAINからrank 2またはrank 4の空間共分散basisを学ぶ候補もnested recording-group CVで評価した。

- outer foldの評価記録はbasis学習から除外
- outer foldの候補選択はinner trainだけで実行
- event mapやnearest real templateは保存しない
- MAIN testは評価しない

一部のouter foldではrank 2が選ばれたが、全calibrationを使ったproduction model selectionではrank 0が
選ばれた。低ランクbasisは安定した改善と判断できなかったため、v5には追加していない。

## 採用した変更

`hierarchical_sensitivity.device_log_sd`だけを次の候補から選択した。

```text
0.00, 0.05, 0.10, 0.15, 0.22 (v3)
```

event-level SDを0.05へ変更する複合候補も比較した。calibration 206イベント・58記録の5-fold grouped
CVとone-standard-error ruleにより、最も単純な`device_log_sd=0.05, event_log_sd=0.10`を採用した。

## ズルを避ける仕組み

- 候補選択はMAIN calibration記録だけ
- event windowではなく元の60秒記録単位でfold分割
- 全候補で同じsimulation数と乱数seed
- validationは候補選択に使用しない
- 過去に確認済みのMAIN test 53イベントを再利用しない
- 新しいevent template、epicenter、qubit別補正を追加しない
- 変更した自由パラメータはdevice-level SDの1個だけ
- 良くならない指標も報告する

## Calibration CV

複合空間scoreはv3を1.0とした相対値で、低いほど良い。

| モデル | 相対score |
|---|---:|
| v3: device SD 0.22 | 1.0000 |
| device SD 0.15 | 0.9521 |
| device SD 0.10 | 0.9304 |
| device SD 0.05（採用） | 0.9200 |

calibration CVでは約8.0%改善した。

## Development validation 56イベント

| 指標（低いほど良い） | v3 | v5 | 変化 |
|---|---:|---:|---:|
| map energy distance | 1.2383 | 1.1057 | 10.7%改善 |
| pairwise energy distance | 0.3127 | 0.2452 | 21.6%改善 |
| mean map RMSE | 0.008594 | 0.008030 | 6.6%改善 |
| anisotropy W1 | 0.07464 | 0.06264 | 16.1%改善 |
| map nearest RMSE | 0.022973 | 0.022811 | 0.7%改善 |
| radius W1 (mm) | 0.07163 | 0.08059 | 12.5%悪化 |
| pairwise nearest RMSE | 0.000343 | 0.000355 | 3.4%悪化 |
| map coverage | 100% | 100% | 維持 |
| pairwise coverage | 100% | 100% | 維持 |

7個の主要誤差の相対変化を同じ重みで平均すると、development validationで約5.7%の総合改善となる。
特に分布全体と平均mapは改善した。一方、個別eventのnearest精度はほぼ同じであり、v5を「個別mapの
高精度再現」と説明してはいけない。

## 時間モデルへの影響

共通区間のpopulation mean temporal RMSE:

| v3 | v5 |
|---:|---:|
| 0.089873 | 0.089941 |

差は約0.08%で、実質的に変化していない。

## 実用上の判断

v5は、同一Google deviceに似た空間統計を持つGNN学習・augmentation・stress-testデータ生成ではv3より
適している。個々の実イベントを再演する用途、microscopic phonon simulation、別deviceへの転用を保証する
ものではない。

validationは今回の候補選択には使っていないが、プロジェクト全体では過去に確認済みなので、新しい完全な
blind testとは呼ばない。最終的な証拠には新しいGoogle記録、またはsimulationで訓練したGNNを記録単位で
held-outした実データへ適用するTSTR評価が必要である。

## 再現方法

```bash
MPLBACKEND=Agg python3 refine_google_device_variability_v5.py
python3 simulate_events.py --profile profiles/google_general_spatial_v5.json \
  --n-events 256 --seed 20260818 --output simulation_general_spatial_v5
python3 -m unittest -v test_simulator.py test_real_event_bank.py
```
