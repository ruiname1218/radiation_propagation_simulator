# 超伝導デバイス外部検証データ調査

調査日: 2026-08-16

## 結論

現在のシミュレータへ最初に追加すべき外部データは次の2件です。

1. Li et al. の63-qubit QP burstデータ（Figshare、CC BY 4.0）
2. Larson et al. のactive gamma irradiationデータ（Zenodo、CC BY 4.0）

前者は5.6マイクロ秒周期の高速なイベント時間発展、後者は距離依存のpoisoning footprintとCu phonon mitigationの検証に使えます。ただし、Google FASTはrelaxation、Li/Larsonデータは主にcharge-parityを観測しているため、raw 0/1値を直接同一視してはいけません。共通の潜在的なphonon/QP伝播モデルの後ろに、観測方式ごとの変換層を置く必要があります。

## 公開済みで利用可能

### A. Cosmic-ray-induced correlated errors in superconducting qubit array

- データ: https://doi.org/10.6084/m9.figshare.28815434
- 論文: https://doi.org/10.1038/s41467-025-59778-z
- ライセンス: CC BY 4.0
- 配布サイズ: 492,301,560 bytes
- デバイス: 63 flipmon qubits、実験では31 qubitを選択
- サンプリング: charge parityを5.6マイクロ秒周期で監視
- 追加情報: 2台のmuon detectorとのcoincidence

配布ZIPの中身も確認した。長時間の集約時系列に加え、SI Fig. 9には19 qubitについて3個のQP burst周辺のraw/smoothed charge-parity時系列がある。公開窓は約1.12 msで、raw samplingは5.6マイクロ秒である。長時間データには599 sのMQSCPJと22,400 sのbit-flip監視が含まれる。

使用できる検証:

- 高速な立ち上がりと減衰
- qubit間の同時相関
- event rateとevent interval
- muon coincidenceの有無による強度・時間形状
- 異なる材料・デバイスでの時間スケール

制限:

- qubit別高速窓は公開された3イベントのみ
- 主観測量がcharge-parityで、Google FASTのrelaxation bitとは異なる
- 選択qubitの数値座標表は配布データ内に見つからず、図のlayoutとの対応作業が必要
- epicenterの真値はない

判定: **最優先で取り込む。高速時間特性と相関の外部検証向け。**

### B. Quasiparticle poisoning with active gamma irradiation

- データ: https://doi.org/10.5281/zenodo.16568030
- 論文: https://doi.org/10.1103/2lyd-8swv
- ライセンス: CC BY 4.0
- 配布サイズ: 13,424,411 bytes
- デバイス: 6 transmon qubits、8 x 8 mm Si chipを2種類
- 条件: back-side Cuなし／1マイクロメートルCuあり
- 放射線源: controlled Co-60 gamma irradiation

配布データを確認すると、長時間charge/parity traces、qubit間coincidence、qubit間距離に対するpoisoning probability、2次元のmodeled/measured footprint、source distance別データが含まれる。論文ではfootprint用データを11.78 h（non-Cu）と5.35 h（Cu）収集している。

使用できる検証:

- 距離に対するpoisoning probability
- 空間的な影響範囲
- qubit間相関
- イベント強度とgamma dose/source distance
- phonon mitigationによる空間形状の変化
- デバイス固有パラメータだけで同じモデル構造を使えるか

制限:

- samplingは用途により250マイクロ秒から10 msで、wavefront速度には不十分
- charge sensorがimpact位置のproxyであり、個々のgammaの正確な衝突座標ではない
- Google FASTと観測方式が異なる

判定: **最優先で取り込む。空間rangeとmitigationの外部検証向け。**

### C. Phonon downconversion to suppress correlated errors

- データ: https://doi.org/10.5281/zenodo.7249678
- 論文: https://doi.org/10.1038/s41467-022-33997-0
- 配布サイズ: 2.8 MB
- デバイス: 各chip 3 qubits、Cuあり／なし
- 実験: controlled pair-breaking phonon injectionとbackground radiation

配布ZIPにはpaper figure用のraw `.dat` が含まれ、pump-probe後の時間応答、3 qubitのdigital parity traces、correlated poisoning rateを取得できる。

使用できる検証:

- phonon注入後の減衰時間
- qubit間の相関
- Cu phonon trapによる応答抑制
- mitigation parameterを変更したときの方向性

制限:

- 3 qubitsなので詳細な空間形状やwavefrontには使えない
- 自然放射線イベントとcontrolled injectionが混在する

判定: **補助検証に使用する。mitigationと時間応答向け。**

### D. Google surface-code syndrome data

- データ: https://doi.org/10.5281/zenodo.13273330
- 内容: Google superconducting processorのsurface/repetition-code memory experiments
- ライセンス: CC BY 4.0
- サイズ: 約5.7 GB、11.6 GB、30.2 GB、65.0 GBの4 ZIP

使用できる検証:

- syndrome生成器の通常時baseline
- detection-event density
- 空間・時間相関
- decoder logical error rate
- 実syndromeとsynthetic syndromeの分布比較

制限:

- radiation event labelやepicenter真値は基本的にない
- 放射線伝播モデル自体の直接検証ではなく、syndrome observation layerの検証用
- データ量が大きいため、最初は最小の5.7 GB archiveだけを使うべき

判定: **生成層は実装済み。次にbaseline fault率とdetection-event分布の較正に使う。**

## データ提供依頼が必要な有力候補

### E. Synchronous detection of cosmic rays and correlated errors

- 論文: https://doi.org/10.1038/s41467-025-61385-x
- 10 transmon qubits、5 x 5 x 0.35 mm Si chip
- 147.1 hの10-qubit同時測定
- cosmic-ray detectorとの同期データ
- 公開状態: corresponding authorsへのreasonable request

高速なqubit relaxationとcosmic-ray timestampを同時に持つため非常に有用。論文の連絡先として Patrick M. Harrington、William D. Oliver、Joseph A. Formaggio が記載されている。

### F. Correlated phase error bursts in Willow

- 論文: https://arxiv.org/abs/2506.18228
- 72-qubit Willowのうち60 qubitsを使用
- 約5マイクロ秒sampling
- relaxation、phase error、repetition-code detection eventを同時に解析
- 公開状態: 著者へのreasonable request

radiation eventと実syndromeを直接結ぶため、GNN/syndrome目的には最も価値が高い。ただし公開ダウンロードはない。

### G. On-demand particle-accelerator events

- 論文: https://arxiv.org/abs/2603.13124
- 8 measured transmon qubits
- 831 tagged linac events
- linac trigger精度: 10マイクロ秒未満
- 公開状態: 公開データrepositoryは確認できず、CLIQUE.Facility@jhuapl.eduへの依頼が必要

発生時刻が既知でイベント数が多く、relaxation/excitation/detuningを測っている。epicenter座標は不明だが、時間モデルの強い外部検証候補になる。

## 推奨する実装順序

1. Larson/Zenodo用loaderを作り、距離-poisoning曲線とmitigation効果を検証する。
2. Li/Figshare用loaderを作り、3高速イベントの立ち上がり・相関・減衰と、長時間event statisticsを検証する。
3. 観測方式を `relaxation`、`charge_parity`、`syndrome` の3 backendに分離する。
4. Iaia/Zenodoでcontrolled injectionとCu mitigationを補助検証する。
5. MIT、Willow、CLIQUEへraw event-window dataを依頼する。
6. 実装済みsyndrome生成層を、Google surface-code datasetの最小archiveでbaseline較正する。

## 外部検証で比較する量

異なる観測方式のraw probabilityを直接比較せず、次の共通量を比較する。

- event onsetからpeakまでの時間
- decay time distribution
- qubit間の同時相関とpairwise correlation
- 距離に対する応答の減衰
- event durationとevent rate
- mitigation前後の相対変化
- eventごとの強度分布
- syndromeではdetection-event density、cluster size、cluster lifetime
