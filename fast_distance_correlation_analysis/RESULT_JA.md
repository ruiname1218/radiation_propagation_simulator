# FAST distance-dependent binary-error correlation

## データと評価方法

- FASTの3イベント、26 qubit、3 us sampling
- 各イベントの検出onset後0--10 msを解析
- correlationは最終0/1 errorから直接計算
- 評価は1イベント全体を外すleave-one-event-out (LOEO)
- FASTは3イベントのみなので、精密な95%母集団区間は主張しない

## モデル比較

| Model | event-mean fit RMSE | LOEO RMSE mean ± SE |
|---|---:|---:|
| Constant (selected) | 0.00573 | 0.00850 ± 0.00230 |
| Exponential | 0.00168 | 0.00726 ± 0.00189 |
| Gaussian | 0.00153 | 0.00723 ± 0.00188 |
| Stretched exponential | 0.00147 | 0.00726 ± 0.00188 |

one-SE ruleで選ばれたモデル: `constant`。

## 解釈上の注意

- FASTはイベント数が3なので、MAINよりイベント間のばらつきの影響が大きい。
- 各イベント内でcorrelationを計算してから等重み平均し、イベント単純連結によるSimpson's paradoxを避けた。
- 0--10 msをまとめたcorrelationには、局所相関だけでなく各イベント内の共通temporal envelopeも含まれる。
- 時間点は3 usごとだが独立試行ではないため、時間点数をイベント数として扱っていない。
- この解析は波面速度そのものではなく、同期binary error correlationの距離依存性を測る。
