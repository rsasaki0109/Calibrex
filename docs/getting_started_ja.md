---
title: はじめに(日本語)
description: Calibrex のインストールから、最初のチェック、結果の読み方、困ったときの対処まで。
---

# はじめに

[English](getting_started.md)

Calibrex は、ロボットに設定されているセンサーのキャリブレーションが今も正しいかを、記録データ(bag)と比べて判定するツールです。ここでいう**キャリブレーション**とは、センサー同士の位置関係のことで、向き(roll、pitch、yaw)と位置(x、y、z)からなります。必要なのは Python 3.10 以降だけで、ROS は要りません。

コマンドの出力と、このページ、[シミュレーター](app/simulate.html?lang=ja)、[bag のチェックページ](app/check.html?lang=ja)、[IMU の校正ページ](app/index.html?lang=ja)、下の[使い方のページ](#next)以外のほとんどのドキュメントは英語です。

<div class="cx-visual"><video controls muted playsinline preload="none" poster="../assets/calibrex-simulation-ja-poster.jpg" aria-label="Calibrex の1分紹介動画(日本語字幕)。キャリブレーションのずれが 3D でどう見えるかと、calibrex check の判定"><source src="../assets/calibrex-simulation-ja.mp4" type="video/mp4"></video></div>

<p class="cx-caption">1分の紹介動画(日本語字幕)。シミュレーションした記録と、それに対する実際の <code>calibrex check</code> の結果です。精度を示すものではありません。ブラウザのシミュレーターを操作する様子は<a href="../assets/calibrex-promo-ja.mp4">こちらの動画</a>にあります。</p>

**どこから始めるか:**

| 手元にあるもの | 始め方 | 時間の目安 |
|---|---|---|
| まだ何もない。まず見てみたい | [ブラウザのシミュレーター](app/simulate.html?lang=ja)(日本語表示、インストール不要)か、[デモ](#demo) | 1分 |
| bag **と**キャリブレーション(`/tf_static`、URDF、Kalibr、FAST-LIO の設定) | [自分の bag をチェックする](#check) | 確認は数秒、実行は数分から |
| bag はあるが、キャリブレーションが**ない** | [bag から推定する](#estimate) | 数分から |
| 同じロボットの bag が複数ある | [`calibrex drift`](tutorials/calibrex_drift_ja.md) | bag 1つにつき数分から |
| rosbag2 はあるが、インストールできない | [ブラウザのチェックページ](app/check.html?lang=ja)(日本語表示)。データは外部に送信されません | 数分から |

## 1. インストール { #install }

```bash
python -m pip install calibrex
calibrex doctor        # 環境に問題がないか確認
```

カメラを含む bag を使う場合は、代わりに `'calibrex[opencv,images]'` をインストールしてください。`camera-imu` と `camera-focal` には OpenCV が、圧縮画像の読み込みには Pillow が必要です。

## 2. 合格と不合格を見てみる { #demo }

```bash
calibrex demo check    # シミュレーションデータ。ダウンロード不要、数秒で終わります
```

IMU と 4D レーダーの小さな bag を作り、2回チェックします。正しい取り付け値では合格(`pass`)し、pitch を 4 度ずらした値では不合格(`fail`)になります。注目するのは、`pairs` の表にある`radar-imu` の行です(ここでは軸ごとに改行しています)。

```text
radar-imu  fail   |delta|/tolerance
                  roll  0.0096/0.501 deg
                  pitch 4.31/0.5 deg [fail]
                  yaw   0.025/0.613 deg
```

これは、「設定されている **pitch** は、記録データから求めた値と 4.31 度ずれている。許容範囲は 0.5 度」という意味です。roll と yaw は問題ありません。HTML のレポートも作られ、その場所が最後に表示されます。

このデータはシミュレーションです。出力の読み方を知るためのもので、Calibrex の精度を示すものではありません。

実際の車のデータでも試せます。KITTI のサーバーから約 650 MB をダウンロードし、その後1分ほどで終わります。

```bash
calibrex demo kitti-check
```

## 3. 自分の bag をチェックする { #check }

**まず、何をチェックできるか確認します。** 数秒で、チェックできるセンサーの組み合わせ、できない場合の理由、実行時間の目安がわかります。

```bash
calibrex check my_bag/ --plan
```

**次に、チェックを実行します。** 最初の2分間を調べ、ブラウザで開けるレポートを書き出します。

```bash
calibrex check my_bag/ --max-duration-s 120 --html check.html
```

コマンドの最後に `--report-lang ja` を付けると、レポートが日本語になります(付けなければ英語です)。端末の表示と JSON は英語のままです。

キャリブレーションは bag の `/tf_static` から読みます。入っていない場合は、普段使っているファイルを`--tf` で渡してください。URDF、Kalibr の `camchain-imucam.yaml`、FAST-LIO や FAST-LIVO の設定、`frames.yaml` が使えます。

```bash
calibrex check my_bag/ --max-duration-s 120 --tf rig.urdf --html check.html
```

レポートを人に渡すときは `--redact-paths` を付けてください。ファイルのパスが最後の名前だけになります。どちらのオプションも、`calibrex estimate` と `calibrex drift` でも使えます。 なお、`--redact-paths` と `--report-lang` は、0.7.5 より後の版で使えます。0.7.5 では `unrecognized arguments` というエラーになります。

!!! note "時間がかかるのは初回だけです"
    LiDAR とカメラの組み合わせでは、全スキャンの位置合わせや全フレームの追跡を行います。共有 CPU での実測では、Hesai LiDAR + IMU の 40 秒分に 8.5 分、Livox MID360 の 180 秒分(位置も推定)に 28 分かかりました([計測の詳細](tutorials/calibrex_check.md#runtime-after-the-speed-up))。結果はキャッシュされるので、同じ bag で別のキャリブレーションを調べるときは数秒で済みます。早く終わらせたいときは、`--pairs imu-lidar` のように組み合わせを絞ってください。

### キャリブレーションがない場合 { #estimate }

bag から推定し、**別の** bag でチェックします。同じ bag でチェックしても、推定に使ったデータに合っていることしかわかりません。

```bash
calibrex estimate my_bag/ --plan      # 数秒。何を推定できるか確認
calibrex estimate my_bag/ --output est/ --html est.html
calibrex check other_bag/ --tf est/frames.yaml --html check.html
```

`est/` には、`frames.yaml`、ROS 2 の static transform、URDF の joint が書き出されます。

**`est/frames.yaml` ができないときは**、6軸すべてを求められたセンサーが1つもなかったということです。向きしか求められない組み合わせもあるので、よく起こります。残りの軸におおよその値を与えて、もう一度推定してください。

```bash
calibrex check my_bag/ --plan --write-frames-template rough.yaml   # 記入用のファイルを作る
calibrex estimate my_bag/ --tf rough.yaml --output est/ --html est.html
```

`rough.yaml` の `TODO` をすべて書き換え、`schema_version` もファイル内の説明のとおりに変更します。x、y、z は定規で測った値で構いません。クォータニオンの `[0, 0, 0, 1]` は「回転なし」という意味です。記録データから求められた軸は、その値に置き換わります。残りの軸には `NOT MEASURED` と付き、測定値として扱われることはありません。`lidar-lidar` と `camera-lidar` はこの値から計算を始めるため、向きを数度以内の誤差で書いておく必要があります。

## 4. 結果を読む { #verdicts }

| 判定 | 意味 | どうするか |
|---|---|---|
| `pass` | 判定できた軸は、すべて記録データと一致している | 何もしなくてよい |
| `pass (partial: roll, pitch only)` | 判定できたのは、ここに書かれた軸だけ | ほかの軸は確認できていないと考える |
| `warn` | 許容範囲を超えた軸がある | 別の bag でも確認する |
| `fail` | 許容範囲の**2倍**を超えた軸がある | 別の bag でも確認し、そこでも `fail` なら推定し直す |
| `inconclusive` | このデータでは判定できなかった。**合格ではありません** | 多くの場合、動きを増やして記録し直す。必要な動きは `next steps` に出る |
| `skipped` | トピック、フレーム、キャリブレーションのどれかがない | 足りないものは `next steps` に出る |

出力の最後にある `next steps` は必ず読んでください。追加するオプションや、記録し直すときに必要な動きが書かれています。判定の決まり方とスキップの理由の一覧は、[`calibrex check` の使い方](tutorials/calibrex_check_ja.md#verdicts)にあります。

よく出てくる言葉:

- **pair(ペア)**: 互いに比べる2つのセンサー。例: `imu-lidar`
- **axis(軸)**: roll、pitch、yaw、x、y、z のそれぞれ。判定は軸ごとに出ます。
- **lever arm(レバーアーム)**: 一方のセンサーから見た、もう一方の位置(x、y、z)
- **observable(可観測)**: その軸を求められるだけの動きが、記録に含まれていること。たとえば、まっすぐ走っただけでは求められない軸があります([理由と、必要な動き](concepts/translation_observability.md))。

## 困ったとき { #stuck }

| 表示や症状 | 対処 |
|---|---|
| `bag not found`、`no bag in this directory` | rosbag2 のディレクトリ(`metadata.yaml` がある場所)、`.db3` か `.mcap` のファイル、または ROS 1 の `.bag` ファイルを指定する |
| `no calibration found` | `--tf ファイル` を付けるか、`calibrex estimate` で推定する。`--write-frames-template frames.yaml` を付けると、bag のセンサーフレーム名が入ったひな形を書き出せる |
| トピックが `UNMAPPED` | そのフレーム名がキャリブレーションにない。`--frame-map /imu=imu_link` のように、自分の環境の名前で対応付ける |
| `no_vehicle_frame` | 地上を走る車両の場合だけ、`--vehicle-frame base_link` のように車体のフレーム名を付ける |
| すべて `inconclusive` になる | 判定したい各軸まわりの回転を含めて、1〜2分記録する。静止や直進だけでは足りない |
| 時間がかかりすぎる | `--max-duration-s 60` を付け、`--pairs` で1つに絞る |
| それ以外 | `calibrex doctor` を実行し、コマンドと出力を添えて [issue を立てる](https://github.com/rsasaki0109/Calibrex/issues) |

## 対応している bag の形式 { #formats }

bag は変換せずにそのまま読めます。形式はファイルから自動で判別します。

- rosbag2(`.db3`)
- ROS 2 の MCAP(チャンク圧縮は `none`、`zstd`、`lz4`)
- ROS 1 の `.bag`(チャンク圧縮は `none`、`bz2`、`lz4`)

圧縮された bag では、追加のパッケージが必要な場合があります([詳細](tutorials/calibrex_check.md#supported-input-formats))。

**Autoware の bag** には、Velodyne の生パケットが記録されています。リポジトリにある`tools/velodyne_scan_to_pointcloud2.py` でセンサーごとの点群に変換すると、`lidar-lidar` を判定できます([Autoware の節](tutorials/calibrex_check.md#autoware-all-sensors-bag1))。

## 次に読むもの { #next }

- [`calibrex check` の使い方](tutorials/calibrex_check_ja.md)(日本語): 調べられる組、記録のしかた、判定の決まり方、CI での使い方
- [`calibrex estimate` の使い方](tutorials/estimate_ja.md)(日本語): 結果の読み方、足りない軸の補い方、書き出されるファイル
- [`calibrex drift` の使い方](tutorials/calibrex_drift_ja.md)(日本語): 取り付けが途中で変わっていないかを調べる

英語のページ:

- [estimate、check、drift の流れ](tutorials/workflow.md): 3つのコマンドを、実際の出力つきで順に説明
- [`check` の全項目](tutorials/calibrex_check.md)
- [カメラの内部パラメータの求め方](tutorials/intrinsics_guide.md)
- [CI で使う](tutorials/calibration_ci.md)
- [SOTA リーダーボード](benchmarks/sota_leaderboard.md): 主張していることと、していないこと。Calibrex はアルファ版の研究用ソフトウェアです
