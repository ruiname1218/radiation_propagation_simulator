# MAIN実イベントbank追加結果

## 追加した実データ

Google公開データの91個のMAIN記録（合計5,460秒）から、matched-filter heightが4以上の
強い放射線イベントを抽出しました。200 msの検出refractory periodに対し、各windowは
発生前20 msから発生後100 msまでの120 msなので、抽出window同士は重なりません。

| データ群 | イベント数 | 時間間隔 | 使用可能な評価 |
|---|---:|---:|---|
| FAST | 3 | 3 us | shape、空間、wavefront、見かけspeed |
| MAIN strong-event bank | 315 | 100 us | 時間shape、strength、decay |
| 合計 | 318 | 混在 | 用途別に分離して使用 |

MAINには27個の測定bitがありますが、公開座標は26個分だけです。この時間評価では空間・epicenter・
wavefront speedを対象外にしています。後続の空間評価はzero-based channel 26を追加channelとして
除外する明示的な仮定に条件付けており、`--excluded-main-channel`で別の除外候補も検査できます。

## 現在のシミュレータに対する未調整評価

FAST profileで生成済みの256 simulated eventsを、MAINに再調整せず比較しました。

| 指標 | 結果 |
|---|---:|
| raw 0--40 ms時間波形がsimulation 95%範囲内 | 11/315（3.5%） |
| baseline除去・正規化shapeが95%範囲内 | 6/315（1.9%） |
| baselineがsimulation 5--95%範囲内 | 0/315 |
| 0--5 ms peakがsimulation 5--95%範囲内 | 214/315（67.9%） |
| 0--40 ms decay tauがsimulation 5--95%範囲内 | 122/315（38.7%） |

実baseline中央値は0.224、simulationは0.120です。peak中央値は実0.526、simulation 0.510で
近い一方、短時間fitのdecay tau中央値は実17.6 ms、simulation 25.5 msでした。

したがって、以前のFAST 3件だけによる「時間特徴3/3が範囲内」という結果は再現されていますが、
時間モデルが長期記録のイベント多様性を表しているとは言えません。現在のsimulationはbaseline、
decay速度、event-to-event variabilityが不足しています。

## 階層モデルによる改善結果

このgroup splitとcalibration-only推定を実装しました。同数256 simulationsによる最終testでは、
raw coverageと正規化shape coverageはいずれも2/53から53/53へ改善しました。正規化shape
nearest RMSEは13.8%改善しましたが、raw nearest RMSEは7.6%悪化しました。

baselineのWasserstein距離は0.1115から0.0131へ改善しました。一方、peak距離は0.0556から
0.0819、decay tau距離は9.03から10.61へ悪化しています。詳細は
`MAIN_HIERARCHICAL_RESULT_JA.md` を参照してください。

## 今後の正しい使い方

315イベントをランダムなwindow単位で分割すると、同じ60秒記録の条件がtrain/testへ漏れる
可能性があります。91個の元datasetを単位として、例えば以下のgroup splitを使います。

- calibration: 60 datasets
- model selection: 15 datasets
- 最終test: 16 datasets

最終16 datasetsは今回一度評価済みです。今後peakやdecayを追加調整する場合、このtestはモデル
選択に使われたデータとなるため、新しいrecordingを最終testとして確保する必要があります。

## 再現方法

```bash
python3 extract_main_event_windows.py
MPLBACKEND=Agg python3 evaluate_main_event_bank.py
python3 calibrate_main_temporal_profile.py
python3 compare_main_temporal_models.py
python3 -m unittest -v test_real_event_bank.py
```

主要出力:

- `real_event_bank/main_strong_events.npz`
- `real_event_bank/main_strong_events.csv`
- `real_event_bank/main_event_bank_audit.json`
- `main_external_validation/main_temporal_fidelity.csv`
- `main_external_validation/main_scalar_fidelity.csv`
- `main_external_validation/main_temporal_fidelity.png`
