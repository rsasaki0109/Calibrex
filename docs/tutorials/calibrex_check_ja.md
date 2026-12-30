---
title: calibrex check の使い方(日本語)
description: calibrex check で調べられるセンサーの組、必要なデータ、判定の決まり方、オプション、CI での使い方。
---

# `calibrex check` の使い方

[English(全項目)](calibrex_check.md)

`calibrex check` は、ロボットに設定されているセンサーのキャリブレーションが、記録データ(bag)と合っているかを判定します。このページは、使うときに必要なことを日本語でまとめたものです。計算方法の細部と実データでの測定結果は、[英語版](calibrex_check.md)にあります。初めての方は、先に[はじめに](../getting_started_ja.md)をどうぞ。

| 知りたいこと | 節 |
|---|---|
| どのセンサーの組を調べられるか | [調べられる組](#pairs) |
| どう記録すればよいか | [記録のしかた](#record) |
| 許容範囲や `fail` はどう決まるか | [判定の決まり方](#verdicts) |
| `skipped` や `inconclusive` になった | [判定が出ないとき](#reasons) |
| 時刻がずれているかもしれない | [時刻のずれ](#clock) |
| CI で使いたい、早く終わらせたい | [CI で使う](#ci)、[時間を短くする](#speed) |

## 基本の流れ { #basic }

```bash
calibrex check my_bag/ --plan                                    # 数秒。何を調べられるか確認
calibrex check my_bag/ --tf rig.urdf --output check.json         # 実行して判定
calibrex check my_bag/ --tf rig_v2.urdf --output check_v2.json   # 別のキャリブレーションで再判定
```

`check` は、組ごとに bag のデータからセンサーの位置関係を推定し、設定されている値と軸ごとに比べます。多くの組では推定値を保存しておくので、同じ bag を別のキャリブレーションで調べ直すときは数秒で済みます。

判定できるのは「この記録と合っているか」です。`fail` が出たら、値を変える前に、同じロボットの別の記録でも確かめてください。

## キャリブレーションの渡し方 { #candidate }

bag に `/tf_static` があれば、そこから読みます。ファイルで渡すときは `--tf` を使います。何度でも指定でき、同じフレームが `/tf_static` にもあるときは、ファイルの値を使います。

| 渡せるファイル | 注意 |
|---|---|
| URDF | 固定の関節だけを読みます。xacro は先に展開してください |
| `frames.yaml`(`slac.check_frames/v0.1`) | `calibrex estimate` が書き出す形式です。`--write-frames-template` でひな形も作れます |
| Kalibr の camchain-imucam | カメラの内部パラメーターも読みます |
| FAST-LIO、FAST-LIO2、Point-LIO、FAST-LIVO の設定ファイル | `extrinsic_R`、`extrinsic_T` を、IMU から見た LiDAR の位置と向きとして読みます |
| FAST-LIVO のカメラのファイル | カメラの内部パラメーターだけです。FAST-LIVO の設定ファイルと一緒に渡します |
| RTK-SLAM の `calib.yaml`、Hilti の `lidar_calibration.yaml` | それぞれのデータセットの形式です |

変換 `T_親_子` は「子フレームの点を親フレームの座標に直すもの」として読みます。逆向きに書かれたファイルを渡すと、`warn` や `fail` になることがあります。逆にすると記録と合う場合は、`next steps` にそう出ます。ただし、逆向きでもこの案内が出ないことがあります。

## トピックとフレームの対応 { #topics }

トピックは型で見分けます。フレームは、メッセージの `header.frame_id` から決めます。うまく対応しないときは、次のオプションで指定してください。

| 困りごと | 指定するもの |
|---|---|
| `frame_id` がキャリブレーションのフレーム名と違う | `--frame-map /imu=imu_link` |
| 2つのセンサーに同じ `frame_id` が付いている | `--frame-map` で、それぞれ本来のフレームを指定 |
| オドメトリが車輪のものか INS のものか分からない | `--topic-kind /odom=wheel`(INS なら `=ins`) |
| カメラの内部パラメーターが bag にない | `--intrinsics /cam0/image_raw=camchain.yaml` |
| カメラだけ別に撮った(画像フォルダーか動画) | `--camera-source cam0=front.mp4`(`camera-imu` と `camera-focal` だけ) |

## 調べられる組 { #pairs }

| 組 | bag に必要なもの | 判定できる軸 |
|---|---|---|
| `imu-lidar` | IMU と LiDAR | roll、pitch、yaw、x、y、z |
| `lidar-lidar` | LiDAR 2台 | roll、pitch、yaw、x、y、z |
| `camera-imu` | カメラと IMU | roll、pitch、yaw |
| `camera-focal` | `camera-imu` と同じ | 焦点距離 `fx`、`fy`(位置関係ではありません) |
| `camera-lidar` | カメラと LiDAR | roll、pitch、yaw。チェッカーボードの記録と `--board` なら x、y、z も |
| `camera-camera` | 視野が重なるカメラ2台 | roll、pitch、yaw |
| `radar-imu` | ドップラー速度の出る 4D レーダーと IMU | roll、pitch、yaw |
| `gnss-lidar` | RTK 相当の GNSS と LiDAR | アンテナの位置 x、y、z |
| `gnss-imu` | `gnss-lidar` と `imu-lidar` に必要なもの | アンテナの位置 x、y、z |
| `lidar-vehicle` | LiDAR(地上の車両) | roll、pitch、yaw |
| `imu-vehicle` | IMU と、同じフレームの INS の速度(地上の車両) | roll、pitch、yaw |
| `ins-lidar` | INS の位置と向き、LiDAR(地上の車両) | roll、pitch、yaw、x、y |
| `lidar-wheel_odometry` | LiDAR と車輪のオドメトリ(地上の車両) | roll、pitch、yaw |

「判定できる軸」は最大の場合です。動きや景色が足りなければ、一部の軸だけになります。

- **カメラの組**には、内部パラメーターが要ります。`camera-imu` と `camera-focal` には OpenCV も必要です(`pip install 'calibrex[opencv]'`)。
- **地上の車両の組**は、`--vehicle-frame base_link` のように車体のフレーム名を指定したときに調べます。手持ちの装置では指定しないでください。
- **`radar-imu`** は、これまでの実データで判定できたのが yaw だけです。
- **`lidar-lidar` と `camera-lidar`** は、設定されている値から計算を始めます。大きく(数度以上)ずれていると、正しい答えにたどり着けないことがあります。

## 記録のしかた { #record }

動きの足りない記録では、判定できない軸が残ります。ある軸まわりの向きのずれは、**ほかの軸まわりに回したとき**に現れます。たとえば roll のずれは、pitch や yaw の動きがないと見えません。

| 組 | 記録の目安 |
|---|---|
| `imu-lidar`、`camera-imu` | 1〜2分。曲がるだけでなく、前後と左右に傾ける動きも入れる |
| `imu-lidar` の x、y、z | 回転を多めに。足りないときは、必要な動きと時間が `next steps` に出ます |
| `radar-imu` | 1分以上。移動しながら、すべての軸まわりに回す |
| `gnss-lidar` | RTK が固定した状態で数分。`--gnss-max-duration-s` で、この組だけ長く調べられます |
| `camera-lidar` | 車、柱、建物の角など、輪郭のはっきりした物が見える場所 |
| `camera-lidar` の x、y、z | 下のチェッカーボードの方法 |

静止や直進だけの記録では、多くの組が `inconclusive` になります。

**カメラと LiDAR の位置を測るとき**は、両方から見えるようにチェッカーボードを持ち、12 通りほどの向きで約2秒ずつ止めます。左右だけでなく上下にも傾け、約 6 m 以内で撮ってください。`7x5x0.08` は、内側の角の数が 7×5、マス目が 0.08 m という意味です。

```bash
calibrex check board_bag/ --pairs camera-lidar --board 7x5x0.08
```

## 結果を読む { #read }

```text
radar-imu  fail   |delta|/tolerance
                  roll  0.0096/0.501 deg
                  pitch 4.31/0.5 deg [fail]
                  yaw   0.025/0.613 deg
```

`pitch 4.31/0.5 deg` は、「設定されている値と推定値の差が 4.31 度、許容範囲が 0.5 度」という意味です。表には次の項目もあります。

- **`unchecked`**: 判定できなかった軸です。`pass` でも、ここにある軸については何も言えません。
- **`detectable`**: 見つけられるずれの大きさです。`pitch 0.8 deg` なら、0.8 度より大きいずれがあれば指摘できます。それより小さいずれは、`pass` でも残っているかもしれません。
- **`time offset`**: センサーどうしの時刻のずれです。報告するだけで、判定しません。

### 判定の決まり方 { #verdicts }

軸ごとに、次の許容範囲と比べます。

> 許容範囲 = 「推定値の標準偏差 × 3」と「下限」の大きいほう

下限は、向きが 0.5 度、位置が 0.02 m です。

| 差の大きさ | 軸の判定 |
|---|---|
| 許容範囲以内 | `pass` |
| 許容範囲を超え、2倍以内 | `warn` |
| 許容範囲の2倍を超える | `fail` |

組の判定は、判定できた軸の中でいちばん悪いものです。全体の判定も、いちばん悪い組に合わせます(悪い順に `fail`、`warn`、`inconclusive`、`pass`)。スキップした組は数えません。1組も実行できなければ `inconclusive` で、`pass` にはなりません。

推定値が信頼できるかも、毎回確かめています。わざとずらした値を、推定に使っていないデータで見分けられなければ、その軸は判定しません。

次の場合は、許容範囲が違います。

- **点ごとの時刻がない点群を使う `imu-lidar`**: スキャン中の動きを補正できないので、向きの下限が 1.5 度になります。
- **`camera-focal`**: 下限は焦点距離の 0.5 % です。

### ほかの欄 { #extras }

- **`closure of the estimates`**: 推定値どうしがつじつまの合うものになっているかを調べます。ここが `fail` のときは、推定のどれかが間違っているので、ほかの判定も割り引いて見てください。全体の判定への影響は `warn` までです。
- **`which frame's rotation the pair errors point to`**: 複数の組にずれがあるとき、1つのセンサーのずれで説明できるかを調べます。参考情報で、判定は変わりません。

### `fail` や `warn` が出たら { #failed }

1. 同じロボットの**別の記録**でも `check` を実行します。本当のずれなら、そちらでも出ます。
2. `camera-lidar` なら、`--html` のレポートで重ね合わせの画像を見比べます。点が物の輪郭に乗っているほうが正しい値です。近くの強い輪郭に引っぱられて、間違った答えを出すことがあるためです。
3. 別の記録でも出るなら、`calibrex estimate` で推定し直し、推定に使っていない記録で確かめます。

使うコマンドは、`next steps` にそのまま出ます。

## 判定が出ないとき { #reasons }

`skipped` や `inconclusive` の組には、理由のコードが付きます。

| コード | 意味 | どうするか |
|---|---|---|
| `missing_topic` | 必要なトピックがない | そのセンサーがなければ、そのままで構いません |
| `no_candidate_calibration` | キャリブレーションがない | `--tf` で渡すか、[`calibrex estimate`](estimate_ja.md) で推定する |
| `frame_not_in_tree` | センサーのフレームが、キャリブレーションにない | `--frame-map` で対応付けるか、`--tf` に加える |
| `frames_not_connected` | 2つのフレームがつながっていない | 間をつなぐ変換を `--tf` に加える |
| `degenerate_frames` | 2つのセンサーに同じフレームが付いている | `--frame-map` で、本来のフレームを指定する |
| `no_vehicle_frame` | 車体のフレームが指定されていない | 地上の車両なら `--vehicle-frame` を付ける |
| `no_shared_view` | 2台のカメラの視野が、ほとんど重なっていない | 視野の重なる組だけを調べる |
| `missing_intrinsics` | カメラの内部パラメーターがない | `--intrinsics` か `--tf` で camchain を渡す |
| `missing_dependency` | ライブラリか、先に必要な組の結果がない | 理由に書かれたものを入れる。または、その組も `--pairs` に加える |
| `unsupported_sensor` | このデータは読めない、または遅すぎる | 理由の欄を見る |
| `not_selected` | `--pairs` か `--camera` で外した | 必要なら加える |
| `estimator_error` | 計算の途中でエラーになった | 理由を添えて [issue](https://github.com/rsasaki0109/Calibrex/issues) へ |
| `estimator_failed` | 答えが出ない、または推定の自己診断に通らなかった | 動きの多い、別の記録で試す |
| `no_judgeable_axes` | どの軸も判定できなかった | [記録のしかた](#record)を見て、動きを増やす |

## 時刻のずれ { #clock }

`imu-lidar` と `camera-imu` は、センサーどうしの時刻のずれを ±1 秒の範囲で探し、見つかったずれを直してから判定します。大きなずれが見つかったときは、時刻同期を確認するよう案内が出ます。

ずれが1つに決まらないときは、間違った答えを出さないよう、影響を受ける軸を判定しません。同じ動きの繰り返しを避け、曲がる動きを増やして、長めに記録してください。繰り返しの多い動きでは、±5 秒を超えるずれを見落とすことがあります。

## CI で使う { #ci }

```bash
calibrex check my_bag/ --tf rig.urdf --output check.json --fail-on partial
```

`--fail-on` に指定した判定か、それより悪い結果になると、終了コードが 1 になります。

| `--fail-on` | 終了コードが 1 になる結果 |
|---|---|
| `fail`(標準) | `fail` |
| `warn` | `fail`、`warn` |
| `inconclusive` | `fail`、`warn`、`inconclusive` |
| `partial` | 上の3つと、判定できなかった軸のある `pass` |
| `never` | なし(判定では 1 になりません) |

**標準のままだと、`warn`、`inconclusive`、一部の軸だけの `pass` は、終了コード 0 で通ります。** 見落としを避けたい CI では `partial` を使ってください。その代わり、正しいキャリブレーションでも、記録の動きが足りないと止まります。

## 時間を短くする { #speed }

| オプション | 効果 |
|---|---|
| `--pairs imu-lidar,camera-imu` | 調べる組を絞る |
| `--max-duration-s 120` | 最初の 120 秒だけを調べる |
| `--no-imu-lidar-translation` | `imu-lidar` の位置を省き、向きだけにする |
| `--camera /cam0/image_raw` | カメラを1台に絞る |

LiDAR の計算は、標準ですべての CPU を使います。推定値の保存先は `~/.cache/calibrex/check` です。消しても、次に計算し直すだけです。

## 保存されるもの { #output }

| オプション | 中身 |
|---|---|
| `--output check.json` | 判定、数値、前提、来歴。推定の根拠のファイルも `check_evidence/` に入ります |
| `--html check.html` | ブラウザで読めるレポート。0.7.5 より後の版では、`--report-lang ja` で日本語になります |
| `--redact-paths` | レポートの中のファイルのパスを、最後の名前だけにします(0.7.5 より後の版) |

保存した結果からも、レポートを作れます。

```bash
calibrex render check.json --html check.html
```

## 次に読むもの { #next }

- [bag のチェックページ](../app/check.html?lang=ja)(日本語表示): インストールせずに、ブラウザで同じチェックを実行できます。データは外部に送信されません
- [`calibrex check` の全項目(英語)](calibrex_check.md): 計算方法、実データでの結果、分かっている限界
- [`calibrex estimate` の使い方](estimate_ja.md): キャリブレーションがないときに、bag から求める
- [`calibrex drift` の使い方](calibrex_drift_ja.md): 時間がたって変わっていないかを調べる
- [3つのコマンドの流れ(英語)](workflow.md)
- [位置(x、y、z)が分かる動き(英語)](../concepts/translation_observability.md)
