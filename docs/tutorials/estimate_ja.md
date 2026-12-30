---
title: calibrex estimate の使い方(日本語)
description: キャリブレーションがないときに、bag のデータからセンサーの取り付け値を求める方法。結果の読み方、足りない軸の補い方、ROS での使い方。
---

# `calibrex estimate` の使い方

[English](estimate.md)

`calibrex estimate` は、キャリブレーションがまだないときに、記録データ(bag)からセンサーどうしの位置と向きを求めます。求めた値は、**別の記録**を使って [`calibrex check`](calibrex_check_ja.md) で確かめます。

```bash
calibrex estimate my_bag/ --plan                                # 数秒。何を推定できるか確認
calibrex estimate my_bag/ --output est/ --html est.html
calibrex check other_bag/ --tf est/frames.yaml                  # 別の記録で確かめる
```

0.7.5 より後の版では、`--report-lang ja` を付けると、レポートが日本語になります。

同じ bag で確かめても、推定に使ったデータに合うことしか分かりません。

## 推定できる組 { #pairs }

必要なデータと求められる軸は、[`calibrex check` の表](calibrex_check_ja.md#pairs)と同じです。ただし、次の点が違います。

| 組 | `estimate` での違い |
|---|---|
| `camera-focal` | 推定しません。焦点距離は[カメラの内部パラメーターの求め方(英語)](intrinsics_guide.md)で求めます |
| `camera-camera` | 推定しません |
| `lidar-lidar` | 大まかな値を `--tf` で渡したときだけ推定します |
| `camera-lidar` | 大まかな値を `--tf` で渡したときだけ推定します。チェッカーボードの記録と `--board` を使う場合は、LiDAR が x 前・z 上に付いていれば要りません |

大まかな値は、向きを数度以内、位置を数十 cm 以内で書いてください。動きの付け方や記録の長さは、[記録のしかた](calibrex_check_ja.md#record)を見てください。

## 結果を読む { #read }

次は、2分ほどの実際の記録での出力です(一部を省略)。

```text
imu-lidar (imu_link / depth_camera_link): partial  T_depth_camera_link_imu_link
  roll   -64.8441 deg +- 0.251  observed
  pitch  +65.3548 deg +- 0.294  observed
  yaw    +72.3625 deg +- 0.247  observed
  x      -                      unobservable (not constrained by the data (reported std 0.02803 m))
  y      -                      unobservable (not constrained by the data (reported std 0.03273 m))
  z      -                      unobservable (not constrained by the data (reported std 0.02292 m))
```

向きの3軸は、標準偏差 0.25〜0.29 度で求められました。位置の3軸は、この記録では求められていません。`+-` の後ろが標準偏差です。

| 軸の状態 | 意味 |
|---|---|
| `observed` | データから求められた。測定値と言えるのは、これだけです |
| `unobservable` | 値を絞り込めなかった。多くの場合、動きが足りません |
| `control_not_detected` | 値は出たが、わざとずらした値と見分けられなかったので、信頼できない |
| `not_estimated` | この方法では求めない軸 |
| `no_estimate` | 計算に失敗し、値が出なかった |

`+-` は同じ記録の中でのばらつきから計算した値です。歩くロボットや自転車に載せた記録では、小さく出すぎることがあります。

## 足りない軸を補う { #prior }

6軸のうち1つでも求められないフレームは、`frames.yaml` に**入りません**。測っていない値を、測ったように見せないためです。向きしか求められない組もあるので、よく起こります。

残りの軸に大まかな値を与えると、書き出せます。

```bash
calibrex check my_bag/ --plan --write-frames-template rough.yaml   # 記入用のファイルを作る
calibrex estimate my_bag/ --tf rough.yaml --output est/ --html est.html
```

`rough.yaml` の `TODO` をすべて書き換え、`schema_version` もファイル内の説明のとおりに変更します。x、y、z は定規で測った値で構いません。

- データから求められた軸は、推定値に置き換わります。
- 残りの軸には、書いた値がそのまま入り、`NOT MEASURED` と付きます。測定値ではありません。

渡した値を測定値に変えたいときは、動きを増やして記録し直します。必要な動きと時間は、`next steps` に出ます。

**カメラと LiDAR の位置**は、チェッカーボードで測れます。[撮り方](calibrex_check_ja.md#record)は `check` と同じです。

```bash
calibrex estimate board_bag/ --board 7x5x0.08 --pairs camera-lidar --output est_board/
```

## 書き出されるファイル { #files }

`--output est/` で、次のファイルができます。フレームの値のファイルは、書き出せたフレームがあるときだけ作られます。

| ファイル | 使いみち |
|---|---|
| `frames.yaml` | `calibrex check --tf` にそのまま渡せます |
| `static_transforms.sh` | ROS 2 の `static_transform_publisher` のコマンド |
| `static_transforms.launch.yaml` | ROS 2 の launch ファイル |
| `joints.urdf.xml` | URDF に貼り付ける関節。ROS 1 では `robot_state_publisher` で読み込みます |
| `fast_lio_extrinsics.yaml` | FAST-LIO、FAST-LIO2、Point-LIO、FAST-LIVO の設定に貼り付ける値。IMU と LiDAR の値を書き出せたとき |
| `camchain-imucam.yaml` | Kalibr の形式。`--tf` で camchain を渡したとき |
| `bag_estimate.json` | すべての推定値と標準偏差、軸の状態、来歴 |

レポートは、後からでも作れます。

```bash
calibrex render est/bag_estimate.json --html est.html
```

## うまくいかないとき { #trouble }

| 症状 | 対処 |
|---|---|
| `frames.yaml` ができない | [足りない軸を補う](#prior) |
| ほとんどの軸が `unobservable` | すべての軸まわりの回転を入れて、1〜2分記録し直す |
| `lidar-lidar` や `camera-lidar` が動かない | `--tf` で大まかな値を渡す |
| カメラの組が動かない | 内部パラメーターを `--intrinsics` で渡す |
| 車体との組が出てこない | 地上の車両なら `--vehicle-frame base_link` を付ける |
| 時間がかかる | `--pairs` で組を絞り、`--max-duration-s 120` で長さを区切る |

## 次に読むもの { #next }

- [`calibrex check` の使い方](calibrex_check_ja.md): 別の記録で確かめる
- [`calibrex drift` の使い方](calibrex_drift_ja.md): 時間がたって変わっていないかを調べる
- [実データでの結果(英語)](../benchmarks/estimate_real_data.md): うまくいかなかった例も載せています
