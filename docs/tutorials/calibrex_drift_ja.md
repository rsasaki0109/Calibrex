---
title: calibrex drift の使い方(日本語)
description: 同じロボットの複数の記録から、センサーの取り付けが途中で変わっていないかを調べる方法。結果の読み方と、drift が出たときの対処。
---

# `calibrex drift` の使い方

[English](calibrex_drift.md)

`calibrex drift` は、**同じロボット**の複数の記録(bag)を比べて、センサーの取り付けが途中で変わっていないかを調べます。別の日の記録や、整備・衝突の前後の記録に使います。基準になるキャリブレーションは要りません。

```bash
calibrex drift day1/ day2/ day3/ --output drift/ --html drift.html
calibrex drift day1/ day2/ day3/ --pairs imu-lidar --max-duration-s 120 --output drift/
```

0.7.5 より後の版では、`--report-lang ja` を付けると、レポートが日本語になります。

- bag は、記録した順に並べてください。
- **3つ以上**あると、どの記録で変わったのかを調べられます。2つだけでは、違いがあっても、どちらが変わったのかは分かりません。
- `--tf`、`--frame-map`、`--vehicle-frame` などは、[`calibrex estimate`](estimate_ja.md) と同じように使えます。

今のキャリブレーションが正しいかどうかは、`drift` では分かりません。それは [`calibrex check`](calibrex_check_ja.md) で調べます。

## 結果を読む { #read }

次は、同じ装置の5つの記録を比べた出力です(途中の列を省略)。最後の1つは、IMU をわざと yaw に 1 度回したものです。

```text
imu-lidar: drift  T_livox_lidar_livox_imu
  axis   stadtgarten_seq1  ...  construction_seq2           sg1_z1p0   max|diff|  min detectable  status
  roll    -0.218 +- 0.058  ...    -0.151 +- 0.053    -0.219 +- 0.058      0.176           0.500  stable
  pitch   +0.114 +- 0.058  ...    +0.081 +- 0.050    +0.112 +- 0.058      0.123           0.500  stable
  yaw     -0.229 +- 0.069  ...    -0.106 +- 0.073    -1.229 +- 0.069      1.123           0.500  drift
  sg1_z1p0 vs the others: roll -0.038 deg, pitch +0.047 deg, yaw -1.047 deg; rotation 1.05 deg
  deviating bag(s): sg1_z1p0
```

yaw だけが変わっていて、外れているのは `sg1_z1p0` だと分かります。

- **`max|diff|`**: 記録どうしの差のうち、最大のもの
- **`min detectable`**: 見つけられる最小の差。これより小さい変化は指摘できません
- **`dt`** の行: 時刻のずれ(ミリ秒)。求められたときに出ます
- **`deviating bag(s)`**: ほかと食い違う記録

## 判定の意味 { #verdicts }

| 判定 | 意味 | どうするか |
|---|---|---|
| `stable` | `min detectable` を超える変化は見つからなかった | 何もしなくてよい。ただし「まったく変わっていない」という意味ではありません |
| `drift` | はっきりした変化があった | [`drift` が出たら](#drifted) |
| `inconclusive` | 2つ以上の記録で測れた軸がなく、比べられなかった | 動きの多い記録を使う([記録のしかた](calibrex_check_ja.md#record)) |

軸は、次の**両方**に当てはまると `drift` になります。

- 記録どうしの差が、許容範囲(「差の標準偏差 × 3」と下限の大きいほう)を超える
- 全体のばらつきが、偶然とは考えにくい(カイ二乗検定、有意水準 0.01)

下限は、向きが 0.5 度、位置が 0.02 m、時刻のずれが 2 ミリ秒(`camera-imu` は 1 ミリ秒)です。点ごとの時刻がない点群を使う `imu-lidar` では、向きの下限が 1.5 度になります。

組の判定は、1つでも `drift` の軸があれば `drift` です。全体の判定は、いちばん悪い組に合わせます(悪い順に `drift`、`inconclusive`、`stable`)。

## `drift` が出たら { #drifted }

取り付けを直す前に、`next steps` を読んでください。センサーが動いたとは限りません。

| 変わったもの | 考えられること | 確かめ方 |
|---|---|---|
| 向きや位置 | センサーの取り付けが動いた | 取り付けを確認し、`calibrex estimate` で推定し直して、別の記録で `check` する |
| `dt` だけ | 時刻同期の設定が変わった | 時刻同期(PTP など)とドライバーの設定を確認する。取り付けの校正をやり直しても直りません |
| 車体との組の roll や pitch | 車体の傾きが変わった(タイヤの空気圧、荷物など) | `imu-lidar` など、車体が関係しない組で比べる |
| 許容範囲をわずかに超えただけ | ただのばらつき。歩くロボット、自転車、手持ちの記録で起こりやすい | 記録を増やして比べる |

## CI や定期点検で使う { #ci }

`--fail-on` に指定した判定か、それより悪い結果になると、終了コードが 1 になります。

| `--fail-on` | 終了コードが 1 になる結果 |
|---|---|
| `drift`(標準) | `drift` |
| `inconclusive` | `drift`、`inconclusive` |
| `never` | なし(判定では 1 になりません) |

一度調べた bag の推定値は、多くの組で保存されています。新しい記録を1つ足して比べ直すときは、主にその分の計算だけで済みます。

## 保存されるもの { #output }

`--output drift/` に、比べた結果の `calibration_drift.json` と、記録ごとの推定値(`記録の名前/bag_estimate.json`)が入ります。レポートは後からでも作れ、元の bag は要りません。

```bash
calibrex render drift/calibration_drift.json --html drift.html
```

`drift` の結果に `calibrex render` を使えるのは、0.7.5 より後の版です。

## 限界 { #limits }

- 同じロボットの記録で、フレーム名も同じである必要があります。
- 2つ以上の記録で測れた軸だけを比べます。
- カメラの内部パラメーターの変化は調べません。

## 次に読むもの { #next }

- [`calibrex check` の使い方](calibrex_check_ja.md)、[`calibrex estimate` の使い方](estimate_ja.md)
- [実データでの結果(英語)](../benchmarks/drift_real_data.md): 見つけられた変化の大きさと、間違って `drift` になった例
