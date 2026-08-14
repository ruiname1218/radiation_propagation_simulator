# 実FASTデータに対するシミュレータ忠実度評価

## 結論

FAST 3件に対しては時間特徴の一致度が改善し、空間特徴も部分的に改善しました。しかし、
新たに抽出したMAIN 315件への未調整評価では時間波形の大半がsimulation分布外でした。
したがって、**現在のモデルはFAST 3件には適合していますが、実イベント全体に高精度とは
言えません**。

旧版と改良版について、それぞれ256 simulated eventsと3 real FAST eventsを、生成時の
パラメータではなく同じ観測後の特徴量で比較しました。さらに、2 real eventsだけで
分布hyperparameterを選び、残る1 eventを評価する3-fold leave-one-event-outを行いました。

## 実装した改善

1. 汎用生成エンジンとdevice profileをJSONで分離
2. device共通感度とevent固有感度からなる階層モデル
3. 物理座標間距離をkernelに使う、時間相関付きGaussian spatial residual
4. 発生直後のprompt jumpと、その後のslow riseを組み合わせた二段階振幅

これらはqubitごとの実測値を直接コピーする実装ではありません。profileは分布の範囲だけを
指定するため、他のlayoutやdeviceにも同じモデル構造を適用できます。ただし現実装のCLIは
Google FASTの26-qubit座標表を標準入力として使っています。

## 評価方法

各イベントから以下を抽出しました。

- 0.3 ms刻み、発生前0.3 msから発生後20.1 msまでの全体error時系列
- 0--0.3 ms、1.2--1.5 ms、10--10.3 msの26-qubit空間map
- event前baselineを引いた同じ空間map
- baseline、peak、rise-to-peak、初期・後期のbetaとlambda

simulationだけで構成したPCA上の5-nearest-neighbour検定と、PCAで捨てられる差も検出する
raw-feature RMSE検定を併用しました。

## 結果

### 1. 主要summary statistics

改良版でも、3 real eventsの21値（7指標 x 3 events）はすべてsimulationの5--95%範囲内でした。
対象はbaseline、300 us平均peak、rise-to-peak、初期・後期のbetaとlambdaです。

### 2. 旧版との同条件比較

| 特徴 | 旧版mean nearest RMSE | 改良版 | 改善率 | 95%外れ（旧→新） |
|---|---:|---:|---:|---:|
| temporal | 0.0381 | 0.0262 | 31.2% | 3/3 → 0/3 |
| spatial raw | 0.1778 | 0.1530 | 14.0% | 3/3 → 2/3 |
| spatial excess | 0.1815 | 0.1522 | 16.1% | 3/3 → 2/3 |
| combined | 0.1397 | 0.1170 | 16.2% | 3/3 → 2/3 |

RMSE改善率はreal eventごとに最も近いsimulationとのRMSEを平均した値です。観測分布の
類似度であり、phonon輸送方程式の物理精度を表す値ではありません。

### 3. leave-one-event-out

各foldではpromptの強さ、spatial residualの強さ、device-level感度分散の8組だけを、残りの
2 eventsから選択しました。held-out eventの値は候補選択に使用していません。

| held-out event | temporal percentile | spatial-excess percentile | 判定 |
|---:|---:|---:|---|
| 0 | 83.7 | 100.0 | 空間のみ95%外 |
| 1 | 85.7 | 67.3 | 両方範囲内 |
| 2 | 73.5 | 89.8 | 両方範囲内 |

時間は3/3、空間は2/3で未使用eventへ移りました。空間改善が単なる全3イベントへの直接fit
だけではない兆候はありますが、event 0を説明する構造がまだ不足しています。

### 4. 時系列全体

改良版のraw時系列では3 eventsすべてがsimulationの95%範囲内でした。最も近いsimulation
とのRMSEは0.0229--0.0293で、旧版の0.0287--0.0458より低下しました。主因は、旧版が
0--0.3 msに予測した平均error fraction約0.19に対し、実データが0.40--0.50であった不一致を、
prompt jumpで表現したことです。

### 5. 空間pattern

改良版のspatial-excess nearest RMSEは0.140--0.168（平均0.152）で、旧版平均0.181から
16.1%低下しました。in-sample raw RMSE判定ではevent 2が95%範囲内へ入りましたが、event
0と1はまだ外れました。LOEOではevent 1と2が範囲内、event 0が外れました。

座標相関residualは有効ですが、単一sourceと滑らかなrandom fieldだけではevent 0の非径方向
構造、複数source、または観測されていない境界条件を十分表せていない可能性があります。

### 6. 既知真値の回復

改良版256 eventsでのepicenter MLE中央値誤差はinside 0.86 mm、edge 1.27 mm、outside
1.82 mmでした。spatial residualを導入した分、旧版より難しい問題になっています。speed
MAEはinside 9.1、edge 7.6、outside 26.4 m/sで、特に観測領域外sourceのspeedはまだ弱く
しか識別できません。これはreal fidelityではなくsimulation内部の識別可能性検査です。

## 判定

| 項目 | 判定 |
|---|---|
| 5軸を操作できるbenchmark generator | 合格 |
| 主要scalar statistics | 暫定合格 |
| FAST時系列の細部 | 暫定合格（3/3範囲内） |
| MAIN時間波形への一般化 | 不合格（raw 11/315範囲内） |
| 26-qubit空間profile | 部分合格（LOEO 2/3） |
| 同一deviceの未使用eventへの一般化 | 部分合格 |
| 未使用deviceへの一般化 | 未評価 |
| 微視的phonon物理の正確性 | 対象外・未検証 |

## 追加した315 MAIN eventsによる外部監査

91個のMAIN記録から、強い独立イベント315件について発生前20 msから発生後100 msまでの
27-channel windowを追加抽出しました。現在のFAST profileを再調整せず比較した結果、raw時間
波形でsimulation 95%範囲内は11/315、baseline除去・正規化shapeでは6/315でした。peak中央値は
実0.526、simulation 0.510と近い一方、baseline中央値は実0.224対simulation 0.120、短時間decay
tau中央値は実17.6 ms対simulation 25.5 msでした。詳細は `REAL_EVENT_BANK_REPORT_JA.md` に示します。

現段階では、**GNNパイプラインのstress-testとpretraining generator**には使えますが、実データを
完全に置き換えるtraining distributionとして使うべきではありません。

## 次の改善

1. event 0についてsingle-source、two-source、boundary reflectionをheld-out比較する
2. `A(t)`, `lambda(t)`, `beta(t)`を独立式でなく階層的joint trajectoryからサンプルする
3. calibration時の乱数依存性を複数seedで評価する
4. event数を増やし、時系列順にtrain/testを分ける
5. 未使用device・別technologyで外部validationする

今回のLOEOも候補範囲の設計前には全データを探索的に見ているため、完全な外部validationでは
ありません。信頼性を主張するには、今後取得されるイベントまたは別deviceを一切再調整せずに
評価する必要があります。

## 再現方法と出力

```bash
python3 simulate_events.py --profile profiles/google_fast.json --n-events 256 \
  --seed 20260814 --output simulation_enhanced_v2
MPLBACKEND=Agg python3 validate_simulator.py --simulation simulation_enhanced_v2
MPLBACKEND=Agg python3 evaluate_simulator_fidelity.py --simulation simulation_enhanced_v2
python3 compare_fidelity_versions.py
python3 cross_validate_simulator.py --events-per-candidate 48
```

主要出力:

- `simulation_enhanced_v2/fidelity_evaluation.png`
- `simulation_enhanced_v2/fidelity_report.json`
- `simulation_model_comparison.csv`
- `simulation_cross_validation/heldout_results.csv`
- `simulation_cross_validation/cross_validation_report.json`
