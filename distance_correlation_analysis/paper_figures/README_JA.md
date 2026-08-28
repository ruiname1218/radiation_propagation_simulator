# 論文用・距離依存Error Correlation図

すべて英語表記。PDF/SVGはベクター形式、PNGは600 dpiで出力した。

## Figure 1: Empirical distance dependence

Google MAIN calibrationのevent後0--10 msにおけるbinary error correlationとGaussian近似。
下段は実測値から近似値を引いたresidual。記録単位bootstrap 95%区間を表示している。

主要結果: `b=0.0539`, `A=0.0611`, `L=3.06 mm`。

## Figure 2: Recording-group model selection

同じ元記録がtrainとheld-outに混ざらない5-fold CV。丸は各fold、菱形は平均±SE。
Gaussianはone-SE ruleで採用されたが、Gaussian、exponential、stretchedの差は非常に小さい。

## Figure 3: Temporal parameter evolution

Gaussian式のoffset `b`、local amplitude `A`、correlation length `L`の時間変化。
横方向のerror barは各時間window、縦方向は記録単位bootstrap 95%区間。

## Figure 4: Calibration-frozen held-out evaluation

Calibrationで決めた式を変更せずvalidation/testへ適用した結果。

- Validation RMSE: `0.00656`
- Test RMSE: `0.01016`

## Figure 5: Real versus simulation

実MAIN calibrationとv5 simulationに同じbinary-correlation推定を適用した直接比較。
下段は`simulation - real`。0--10 ms curve RMSEは
`0.00557`。

## Figure 6: Simulation mismatch by time

simulation-to-real RMSEを時間window別・split別に表示。どの時間領域で差が大きいかを示す。

## Supplementary Figure 1

5つの独立時間windowと0--10 ms pooled windowの距離相関曲線。

## Figure 7 / Supplementary Figure 2

Constant、exponential、Gaussian、stretched exponentialの曲線と残差を直接比較。
Exponentialの0--10 ms calibration fitでは`L`が上限50 mmへ達しており、個々のパラメータは安定に
識別できない。一方、観測範囲内の予測曲線とCV誤差はGaussianやstretchedに近い。

## 注意

- 測定対象は最終0/1 errorの同期Pearson correlation。
- simulator内部のlatent Gaussian covarianceそのものではない。
- Gaussianは唯一正しい形だと確定したわけではない。
- testは今回のmodel selectionには未使用だが、プロジェクト全体では過去に確認済みであり、完全に新しいblind testではない。
- MAINの時間分解能ではmicrosecond wavefrontを直接評価できない。
