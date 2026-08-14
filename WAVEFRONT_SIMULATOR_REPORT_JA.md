# Wavefront形状・speedモデルの実装と評価

## 実装したモデル

FASTの3 us時系列を対象に、以下の32候補を比較しました。

- single-source / two-source
- direct wave / chip境界のimage-source reflection
- circular / elliptical geometry
- ballistic / diffusive arrival law
- sharp / broad wavefront rise

diffusiveの場合は速度と呼ばず、`diffusion_coefficient_mm2_per_ms`としてballistic speedから
単位を分離しました。さらに座標相関を持つlocal arrival-time jitterを導入しました。

## 評価方法

各qubitの立ち上がりから以下を比較しました。

- 中央値を引いた19 common-qubitのt50 arrival-time shape
- 25%から75%までのrise width
- circular fitによる見かけのexpansion speed

3イベントのうち2件だけで候補を選び、残る1件を評価するleave-one-event-outを5 seedsで
繰り返しました。合計15 held-out evaluationsです。

## モデル選択結果

| 要素 | 選択結果 |
|---|---:|
| sharp front | 15/15 |
| ballistic | 15/15 |
| two-source | 10/15 |
| single-source | 5/15 |
| reflection | 7/15 |
| direct | 8/15 |
| circular | 10/15 |
| elliptical | 5/15 |

ballisticとsharp frontは安定しています。一方、source数、reflection、geometryは安定せず、
単一構造へ固定する根拠がありません。そのため新profileではballistic＋sharpを固定し、残りを
混合分布にしました。

## Held-out結果

| 特徴 | 平均nearest RMSE | 95%外れ |
|---|---:|---:|
| arrival-time shape | 101.2 us | 0/15 |
| apparent speed | 0.35 m/s | 0/15 |
| log rise width | 1.17 | 5/15 |

rise widthは旧broad候補の14/15外れから5/15外れへ改善しました。残る5件はすべてreal event 1
のfoldであり、このイベントのqubit別rise-width patternは他2イベントから一般化できていません。

見かけspeedが近いことはphonon group velocityの検証ではありません。real circular fit自体も
約13--27 m/sで、threshold法では約4.5--57.5 m/sへ変化します。ここで再現したのはlogistic-rise
t50から得るqubit-response expansionです。

## 完全時空間profileの再評価

新しい`google_fast_wavefront.json`で256 eventsを生成し、従来の改良FAST profileと比較しました。

| 特徴 | 従来mean nearest RMSE | 新profile | 改善率 | 新profileのraw 95%外れ |
|---|---:|---:|---:|---:|
| temporal | 0.0262 | 0.0236 | 9.9% | 2/3 |
| spatial raw | 0.1530 | 0.1497 | 2.2% | 0/3 |
| spatial excess | 0.1522 | 0.1459 | 4.1% | 0/3 |
| combined | 0.1170 | 0.1141 | 2.5% | 0/3 |

主要summary 21値はすべてsimulationの5--95%範囲内です。temporal nearest RMSEは低下しましたが、
simulation分布が狭くなったためraw k5判定では2/3が外れました。PCA temporal判定では3/3が
範囲内です。したがって時間分布についてはMAIN階層profileを使い、FAST wavefront profileと
役割を分ける必要があります。

## 制約と次の課題

- FAST実イベントは3件だけ
- source数・reflection・geometryの識別は不安定
- event 1のrise-width patternは未再現
- two-source生成をsingle-source推定器で解析すると、edge speed回復が不安定になる
- MAINは27 channelsに対して公開座標が26個なので空間検証へ使えない

新しいFAST記録がない限り、これ以上同じ3件へ合わせると過学習になります。現時点では新profileを
GNNのwavefront stress-testに使い、最終的な物理精度は追加FASTイベント取得後に評価すべきです。

## 再現方法

```bash
MPLBACKEND=Agg python3 evaluate_wavefront_simulator.py \
  --seeds 5 --events-per-candidate 64 --output wavefront_simulator_evaluation_v2
python3 simulate_events.py --profile profiles/google_fast_wavefront.json \
  --n-events 256 --seed 20260815 --output simulation_fast_wavefront
MPLBACKEND=Agg python3 evaluate_simulator_fidelity.py --simulation simulation_fast_wavefront
```

主要出力:

- `wavefront_simulator_evaluation_v2/heldout_wavefront_results.csv`
- `wavefront_simulator_evaluation_v2/selection_frequency.csv`
- `wavefront_simulator_evaluation_v2/wavefront_model_selection.png`
- `simulation_fast_wavefront/fidelity_evaluation.png`
