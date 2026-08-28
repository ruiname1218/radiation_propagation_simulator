# Qubit間の距離依存error correlation分析

## 何を調べたか

2つのqubitが同じタイミングで一緒にerrorになりやすいかを、Google MAINの実0/1データから直接計算した。

qubit `i`と`j`のerrorをそれぞれ`X_i`, `X_j`とする。

```text
X_i = 1 : error
X_i = 0 : no error
```

まず、偶然に同時errorになる分を除いたconnected covarianceを計算する。

```text
C_ij = E[X_i X_j] - E[X_i]E[X_j]
```

次に、qubitごとのerror rateの違いを正規化する。

```text
rho_ij = C_ij / sqrt[p_i(1-p_i) p_j(1-p_j)]
```

`rho_ij`はbinary errorのPearson correlationである。

- `rho_ij > 0`: 一緒にerrorになりやすい
- `rho_ij = 0`: 独立に近い
- `rho_ij < 0`: 反対の動きをしやすい

最後に、同じ距離binに入るqubitペアを平均して`rho(d)`を作った。

```text
rho(d) = average of rho_ij for pairs separated by distance d
```

## ズルを避けた評価

- functional formの選択にはMAIN calibration 206イベント・58記録だけを使用
- event単位ではなく元の60秒記録単位で5-fold CV
- validation/testはGaussian・exponentialなどの選択に不使用
- bootstrapもeventやtime sampleではなく元記録単位
- simulationにも完全に同じ0/1 correlation推定を適用
- 既存シミュレータ内部のGaussian covariance値を実データの答えとして流用していない

MAIN testは今回のmodel selectionには使っていないが、プロジェクト全体では過去に確認済みなので、新しい
完全なblind testとは呼ばない。

## 距離減衰モデルの比較

calibration recording-group CVで4種類を比較した。

```text
constant:     rho(d) = b
exponential:  rho(d) = b + A exp(-d/L)
Gaussian:     rho(d) = b + A exp[-0.5(d/L)^2]
stretched:    rho(d) = b + A exp[-(d/L)^alpha]
```

| モデル | Held-out RMSE（低いほど良い） |
|---|---:|
| constant | 0.03154 |
| exponential | 0.02381 |
| Gaussian | 0.02374 |
| stretched exponential | 0.02373 |

one-standard-error ruleではGaussianを採用した。constantより距離依存モデルが良いので、距離効果は確認
できる。一方、Gaussian、exponential、stretched exponentialの差は非常に小さい。このデータだけから
「Gaussianだけが唯一正しい」とは言えない。

## 実データから得た数式

event後0--10 msをまとめたcalibration結果は次である。

```text
rho(d) = 0.0539 + 0.0611 exp[-0.5(d / 3.06 mm)^2]
```

recording bootstrapによる95%区間:

```text
long-range offset b:       0.0407 -- 0.0665
distance amplitude A:      0.0499 -- 0.0726
correlation length L:      2.62 -- 3.59 mm
```

`b`が0より大きいのは、遠いqubit同士にもevent strengthや共通の時間変化によるcommon-mode correlationが
残ることを表す。`A`と`L`が距離依存の局所成分である。

## 時間window別の結果

| eventからの時間 | offset `b` | amplitude `A` | `L` (mm) | `L`の95%区間 (mm) |
|---|---:|---:|---:|---:|
| 0--0.5 ms | 0.0676 | 0.0847 | 2.70 | 2.09--3.53 |
| 0.5--1.5 ms | 0.0456 | 0.1067 | 3.36 | 2.66--4.57 |
| 1.5--3 ms | 0.0493 | 0.0924 | 3.19 | 2.71--3.89 |
| 3--5 ms | 0.0594 | 0.0598 | 2.83 | 2.34--3.55 |
| 5--10 ms | 0.0442 | 0.0412 | 3.07 | 2.46--4.20 |

主な解釈:

- event直後は近いqubit同士の相関が強い
- 距離が大きくなるほど相関は弱くなる
- 距離依存成分`A`は時間とともに弱くなる
- correlation lengthはおおむね約3 mm
- 遠距離でも約0.04--0.07のcommon-mode correlationが残る

baselineでは距離変化が小さく、Gaussian fitの`L`が上限50 mmへ到達した。これは50 mmの物理相関長を
意味せず、baselineから有限のcorrelation lengthを識別できなかったという意味である。

## Validation/Testへの固定モデル予測

calibrationで決めたGaussian式を変更せず、0--10 msの曲線を評価した。

| 評価記録 | Weighted RMSE |
|---|---:|
| validation | 0.00656 |
| test | 0.01016 |

validationとtestでも、近距離で強く遠距離で弱くなる傾向は残った。ただしtestでは遠距離correlationが
calibrationより少し強い。

## v5 simulationとの比較

v5 simulationの0--10 ms fit:

```text
rho_sim(d) = 0.0362 + 0.0817 exp[-0.5(d / 3.75 mm)^2]
```

実calibrationとの比較:

| パラメータ | 実MAIN | v5 simulation |
|---|---:|---:|
| long-range offset | 0.0539 | 0.0362 |
| local amplitude | 0.0611 | 0.0817 |
| correlation length | 3.06 mm | 3.75 mm |
| curve RMSE | - | 0.00557 |

v5は0--10 msの距離曲線全体を比較的よく再現している。一方で、simulationは局所成分が強く長く届き、
遠距離common-mode成分が弱い。つまり完全一致ではなく、次の空間較正で改善できる具体的な差が見つかった。

## 既存のシミュレータ式との違い

既存式:

```text
Cov_field(i,j) = sigma^2 exp[-0.5(d_ij/L)^2]
```

これは内部continuous random fieldを生成するための仮定である。今回測った`rho_ij`は、そのfield、空間応答、
baseline、common-mode、Bernoulli samplingをすべて通った後の最終0/1 error correlationである。したがって、
内部fieldの`L`と今回推定した約3 mmを同じ値として直接置き換えてはいけない。

## 重要な制限

- raw synchronous correlationにはevent strengthと共通temporal envelopeの効果も含まれる
- そのためGaussian式にlong-range offset `b`を入れている
- 1 mm binより1.4 mm binの相関が少し高く、完全な単調減少ではない
- MAINの100 us samplingではmicrosecond wavefront correlationは測れない
- 26 qubitの限られたgeometryによる距離binの偏りがある

次の厳密化として、event strengthと時間profileを条件付けて除いたresidual correlationも計算すると、局所的な
相互作用だけをさらに分離できる。

## 再現方法

```bash
MPLBACKEND=Agg python3 analyze_distance_correlation.py
python3 -m unittest -v test_distance_correlation.py
```

主な出力:

- `distance_correlation_analysis.png`: 相関曲線、model selection、simulation比較
- `correlation_by_distance.csv`: 実データの距離bin別相関と95%区間
- `model_selection_summary.csv`: 距離減衰モデルのCV比較
- `heldout_prediction.csv`: calibration固定モデルのvalidation/test評価
- `parameter_confidence_intervals.csv`: 記録bootstrap区間
- `simulation_correlation_by_distance.csv`: v5の相関曲線
- `simulation_vs_real_rmse.csv`: 実データとv5の曲線RMSE
- `report.json`: 機械可読レポート
