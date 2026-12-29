// The Japanese of the sentences calibrex check (reasons, notes, progress) and the pages' Python worker
// write in English. A {placeholder} takes any text, {n}, {m} and {k} a number; {rest} is translated
// in turn. {axes} of the first one repeats the list the page shows below it. Any other sentence is
// shown as it was written.
CalibrexI18n.addSentences({
  "no axis was constrained by the data: {axes}": "この記録では、どの軸も判定できませんでした。",
  "the estimator did not produce an estimate: {rest}": "推定値を求められませんでした。{rest}",
  "the estimator failed its own held-out check, so its estimate is not a reliable yardstick: {rest}": "推定が自己診断に通らなかったため、推定値を基準として使えません。{rest}",
  "{n} radar windows of {s} s with ego velocities; at least {least} are needed": "レーダーの速度が得られた {s} 秒の区間が {n} 個しかありません(少なくとも {least} 個必要です)",
  "too few samples with map correspondences to solve": "地図と対応がとれるスキャンが少なすぎて、解けませんでした",
  "the estimator produced no rotation": "向きの推定値がありません",
  "not constrained by the data (reported std {std})": "この記録では値を十分に絞り込めません(推定値の標準偏差 {std})",
  "the estimator's known-bad control on this axis ({amount}) was not detected on held-out data (delta chi-square {score}), so the estimate is not trusted as a yardstick":
    "この軸をわざと {amount} ずらしても、検証用に取り分けたデータで見分けられませんでした(カイ二乗の差 {score})。そのため、推定値を基準として使いません",
  "the estimator's known-bad control on this axis ({amount}) was not detected on held-out frames (t = {score}), so the estimate is not trusted as a yardstick":
    "この軸をわざと {amount} ずらしても、検証用に取り分けた画像で見分けられませんでした(t = {score})。そのため、推定値を基準として使いません",
  "translation is not estimated: the edge objective sees it only through parallax, and on the recordings evaluated its estimate differed from the reference by up to 11 cm; a checkerboard recording with --board measures it":
    "位置は推定しません。輪郭の重ね合わせでは、位置のずれは視差を通してしか見えず、評価した記録では参照値との差が最大 11 cm ありました。チェッカーボードを撮った記録と --board を使えば測れます",
  "The fit stopped at the edge of its +/-{ms} ms search, so the true offset may be larger: check the sensors' time synchronization":
    "推定が探索範囲(±{ms} ms)の端で止まったので、本当のずれはもっと大きいかもしれません。センサーの時刻同期を確認してください",
  "A clock offset under about {ms} ms would not show in this recording: record while the rig turns to check the clocks":
    "この記録では、約 {ms} ms より小さい時刻のずれは見えません。時計を確かめるには、装置を回しながら記録してください",
  "This recording cannot show even a {ms} ms clock offset, so the clocks are unchecked: record while the rig turns to check the clocks":
    "この記録では {ms} ms の時刻のずれさえ見えないため、時計は確認できていません。確かめるには、装置を回しながら記録してください",
  "The target's stamps look {ms} ms early, and the axes trust them: with that corrected, the {axis} error reads {after} instead of {before}. Check the clocks before changing the mounting":
    "2台目の時刻は {ms} ms 早いようですが、各軸はその時刻を信じて計算しています。補正すると、{axis} の差は {before} ではなく {after} になります。取り付け値を変える前に、時計を確認してください",
  "The target's stamps look {ms} ms late, and the axes trust them: with that corrected, the {axis} error reads {after} instead of {before}. Check the clocks before changing the mounting":
    "2台目の時刻は {ms} ms 遅いようですが、各軸はその時刻を信じて計算しています。補正すると、{axis} の差は {before} ではなく {after} になります。取り付け値を変える前に、時計を確認してください",
  "The target's stamps look {ms} ms early, and the axes trust them: with that corrected, the {axis} error reads {after} instead of {before}. Check the clocks and the stamping (a sweep read as one rigid scan can look up to half a sweep early) before changing the mounting":
    "2台目の時刻は {ms} ms 早いようですが、各軸はその時刻を信じて計算しています。補正すると、{axis} の差は {before} ではなく {after} になります。取り付け値を変える前に、時計と時刻のつけ方を確認してください(時間をかけて撮ったスキャンを一瞬のものとして読むと、最大でその半分の時間だけ早く見えます)",
  "The target's stamps look {ms} ms late, and the axes trust them: with that corrected, the {axis} error reads {after} instead of {before}. Check the clocks and the stamping (a sweep read as one rigid scan can look up to half a sweep early) before changing the mounting":
    "2台目の時刻は {ms} ms 遅いようですが、各軸はその時刻を信じて計算しています。補正すると、{axis} の差は {before} ではなく {after} になります。取り付け値を変える前に、時計と時刻のつけ方を確認してください(時間をかけて撮ったスキャンを一瞬のものとして読むと、最大でその半分の時間だけ早く見えます)",
  "Simulated data: the verdicts show how calibrex check responds to the injected error, noise, length and motion, not its accuracy on a real recording.":
    "シミュレーションのデータです。加えたずれ、ノイズ、長さ、動きに calibrex check がどう反応するかを示すもので、実際の記録での精度を示すものではありません。",
  // progress
  "reference LiDAR odometry + map ({topic})": "1台目の LiDAR の動きと地図を作成中({topic})",
  "target scans against the reference map ({topic})": "2台目のスキャンを地図に合わせています({topic})",
  "clock offset probe": "時刻のずれを調べています",
  "camera-lidar: pairing {image} with {cloud}": "camera-lidar: {image} と {cloud} を対応づけています",
  "camera-lidar: preparing {n} frame(s)": "camera-lidar: {n} 枚を準備中",
  "camera-lidar: maximising the edge-alignment objective": "camera-lidar: 輪郭の重なりが最もよくなる向きを探しています",
  "camera-lidar: jackknife fit {n}": "camera-lidar: 一部を除いて解き直しています({n})",
  "camera-lidar: profiling the objective along each rotation axis": "camera-lidar: 回転軸ごとに重なり具合を調べています",
  "camera-lidar: searching from the profile maxima ({at})": "camera-lidar: 有望な向きから探し直しています({at})",
  // the worker
  "Loading Python and Calibrex (about 30 MB the first time)…": "Python と Calibrex を読み込み中…(初回は約 30 MB)",
  "Loading Python…": "Python を読み込み中…",
  "Loading NumPy, SciPy, Pydantic, PyYAML, SQLite…": "NumPy、SciPy、Pydantic、PyYAML、SQLite を読み込み中…",
  "Installing Calibrex {version}…": "Calibrex {version} をインストール中…",
  "Loading OpenCV for the camera pairs (about 50 MB the first time)…": "カメラの組に使う OpenCV を読み込み中…(初回は約 50 MB)",
  "Failed to load Python: {error}": "Python を読み込めませんでした: {error}",
});

// Those of a bag's plan and of the other pairs, shown on the bag check page.
CalibrexI18n.addSentences({
  // why a pair is skipped, or a run would skip it
  "a run would skip it: {rest}": "実行してもスキップされます: {rest}",
  "a run may skip it: {rest}": "実行するとスキップされるかもしれません: {rest}",
  "a run may not judge it: {rest}": "実行しても判定できないかもしれません: {rest}",
  "in the first {n} s, {rest}": "最初の {n} 秒では、{rest}",
  "{topic} runs at about {n} Hz, and {pair} needs at least {m} Hz": "{topic} は約 {n} Hz ですが、{pair} には {m} Hz 以上が必要です",
  "the recording is {n} s long, and camera-imu needs {m} windows of {k} s (at least about {least} s)":
    "記録は {n} 秒ですが、camera-imu には {k} 秒の区間が {m} 個(少なくとも約 {least} 秒)必要です",
  "the recording is {n} s long, and camera-focal reuses camera-imu, which needs {m} windows of {k} s (at least about {least} s)":
    "記録は {n} 秒ですが、camera-focal が使う camera-imu には {k} 秒の区間が {m} 個(少なくとも約 {least} 秒)必要です",
  "it is computed from {pair}, which would be skipped": "計算のもとになる {pair} がスキップされるためです",
  "{topic}: fewer than two usable GNSS fixes of {n} (no fix {none}, std over {m} m {noisy}, unknown covariance {unknown}, invalid {invalid})":
    "{topic}: 測位 {n} 件のうち、使えるものが2件未満です(測位なし {none}、標準偏差が {m} m 超 {noisy}、精度不明 {unknown}、不正 {invalid})",
  "no topic for: {slots} (odometry/twist topics of unknown kind: {topics}; classify them with --topic-kind TOPIC=wheel|ins)":
    "必要なトピックがありません: {slots}(種類の分からないオドメトリや速度のトピック: {topics}。「トピックの種類」(--topic-kind TOPIC=wheel|ins)で指定できます)",
  "no topic for: {slots}": "必要なトピックがありません: {slots}",
  "needs two distinct {kind} sensors, found one": "{kind} が2台必要ですが、1台しか見つかりません",
  "no candidate extrinsics were found": "設定されている取り付け値が見つかりません",
  "no check method is wired for {pair} yet": "{pair} のチェックにはまだ対応していません",
  "vehicle pairs assume ground-vehicle motion and are opt-in: pass --vehicle-frame <frame> to check them on a ground vehicle":
    "車体との組は地上の車両の動きを前提にしているので、指定したときだけ対象になります。車両の記録なら、車体のフレームを指定してください(--vehicle-frame)",
  "topic {topic} (header frame '{frame}') maps to no frame in the candidate tree": "トピック {topic}(ヘッダーのフレーム '{frame}')に対応するフレームが、設定されている値の中にありません",
  "topic {topic} maps to no frame in the candidate tree": "トピック {topic} に対応するフレームが、設定されている値の中にありません",
  "frame '{frame}' of {sensor} is not in the candidate tree": "{sensor} のフレーム '{frame}' が、設定されている値の中にありません",
  "frames '{a}' and '{b}' are in different trees": "フレーム '{a}' と '{b}' は別々の木にあり、つながっていません",
  "the {kind} data of {topics} is stamped in the vehicle frame '{frame}' itself (typically a cloud or IMU stream already transformed into base_link), so the candidate extrinsic is the identity by construction and says nothing about the physical mounting":
    "{topics} の {kind} データには、車体のフレーム '{frame}' がそのまま付いています(すでに base_link に変換された点群や IMU によくあります)。取り付け値は必ず「ずれなし」になり、実際の取り付けについては何も分かりません",
  "both sensors are stamped in the same frame '{frame}' (typically streams already transformed into base_link), so the candidate extrinsic is the identity by construction and says nothing about the physical mounting; point the topics at their sensor frames with --frame-map, or give the sensor frames in --tf":
    "2つのセンサーに同じフレーム '{frame}' が付いています(すでに base_link に変換されたデータによくあります)。取り付け値は必ず「ずれなし」になり、実際の取り付けについては何も分かりません。「フレームの対応」(--frame-map)で本来のセンサーのフレームを指定するか、キャリブレーションファイル(--tf)にセンサーのフレームを入れてください",
  "{pair} was not selected by --pairs": "{pair} は実行する組に選ばれていません",
  "camera {camera} was not selected by --camera": "カメラ {camera} は選ばれていません(--camera)",

  // notes on the topics and the calibration files
  "read {n} tf_static message(s) from {m} topic(s)": "tf_static のメッセージ {n} 件を {m} 個のトピックから読みました",
  "{n} later message(s) changed a transform value; the latest is used": "後のメッセージ {n} 件で値が変わっています。最後の値を使います",
  "{label} overrides bag tf_static for frame '{frame}' (parent '{old}' -> '{new}')": "フレーム '{frame}' は、bag の tf_static より {label} を優先します(親 '{old}' → '{new}')",
  "{n} fixed joint(s) read": "固定された関節 {n} 個を読みました",
  "{n} non-fixed joint(s) ignored": "固定されていない関節 {n} 個は使いません",
  "extrinsics are read as T_parent_sensor with quaternion order x, y, z, w": "取り付け値は T_parent_sensor、クォータニオンは x, y, z, w の順として読みました",
  "kind '{kind}' set by --topic-kind": "種類は指定どおり '{kind}' としました(--topic-kind)",
  "Autoware VelocityReport is the vehicle's own speed report": "Autoware の VelocityReport は、車両自身が報告する速度です",
  "a radar: its points carry a Doppler velocity ({field})": "点にドップラー速度({field})があるので、レーダーとして扱います",
  "the first message could not be read ({error})": "最初のメッセージを読めませんでした({error})",
  "raw Velodyne packets (velodyne_msgs/msg/VelodyneScan), not read by the check; convert them to per-sensor point clouds with tools/velodyne_scan_to_pointcloud2.py and check the converted bag":
    "Velodyne の生パケット(velodyne_msgs/msg/VelodyneScan)は、そのままではチェックできません。tools/velodyne_scan_to_pointcloud2.py でセンサーごとの点群に変換した bag を使ってください",

  // why a pair or an axis has no verdict
  "the estimator produced no estimate": "推定値がありません",
  "the estimator produced no estimate: {rest}": "推定値がありません。{rest}",
  "the estimator failed its own held-out check, so its estimate is not trusted: {rest}": "推定が自己診断に通らなかったため、推定値は使えません。{rest}",
  "the estimator raised {error}": "計算中にエラーが起きました: {error}",
  "this estimator does not estimate this axis": "この方法では、この軸は推定しません",
  "not constrained by the data": "この記録では値を十分に絞り込めません",
  "constrained only by a declared prior, not by the data": "事前の値だけで決まっていて、データからは分かりません",
  "the estimator reported no value": "推定値がありません",
  "the translation of {frames} is not estimated": "{frames} の位置は推定しません",
  "The translation is not estimated.": "位置は推定しません。",
  "the GNSS antenna's orientation is not defined: the lever arm is a point offset, so the candidate's rotation about the antenna is not judged":
    "GNSS アンテナには向きがなく、分かるのは位置だけなので、向きは判定しません",
  "optima from different search starts differ on this axis by up to {n} deg (above {m} deg), so the data support no single value; the candidate may be off on this axis":
    "探し始める向きによって、この軸の答えが最大 {n}° 食い違います({m}° 超)。データからは1つの値に決まりません。設定されている値がこの軸でずれている可能性もあります",
  "the motions do not tell its clock offset": "この動きからは、時刻のずれが分かりません",
  "the motions do not tell which way up the LiDAR is: record longer, with more turns": "この動きからは、LiDAR の上下が分かりません。曲がる動きを増やして、長めに記録してください",
  "no focal length was constrained by the data: {rest}": "この記録では、焦点距離を絞り込めませんでした: {rest}",
  "no axis was observed": "どの軸も測れませんでした",
  "no IMU topic for the pair": "この組の IMU のトピックがありません",
  "{topic} has no images": "{topic} に画像がありません",
  "{topic} runs at about {n} Hz; camera-imu compares image rotations with the gyro over at most {m} s, so it needs at least {k} Hz":
    "{topic} は約 {n} Hz です。camera-imu は長くても {m} 秒ごとの画像の回転をジャイロと比べるので、{k} Hz 以上が必要です",
  "{topic} has no usable per-point time field, so its scans cannot be deskewed ({flag} none treats them as rigid scans)":
    "{topic} の点には使える計測時刻がないため、動きによるゆがみを補正できません({flag} none なら、一瞬で撮ったものとして扱います)",
  "no intrinsics for {topic}: give a camchain with --intrinsics {again}=FILE (calibrex intrinsics guide or rotate writes one) or record a CameraInfo topic next to the image topic":
    "{topic} の内部パラメーターがありません。camchain を --intrinsics {again}=FILE で指定する(calibrex intrinsics の guide か rotate で作れます)か、画像と一緒に CameraInfo のトピックを記録してください",
  "CameraInfo {topic} is uncalibrated (K is zero)": "CameraInfo {topic} は未校正です(K が 0)",
  "camera-imu needs OpenCV: pip install 'calibrex[opencv]'": "camera-imu には OpenCV が必要です: pip install 'calibrex[opencv]'",
  "{topic} reports zero velocity in every message": "{topic} の速度は、すべてのメッセージで 0 です",
  "the pair needs a radar topic and an IMU topic": "この組には、レーダーと IMU のトピックが必要です",
  "GNSS topic(s) {topics} are not sensor_msgs/NavSatFix": "GNSS のトピック {topics} は sensor_msgs/NavSatFix ではありません",
  "no image of {left} and {right} within {n} ms of each other": "{left} と {right} の画像で、時刻の差が {n} ms 以内の組がありません",
  "under the candidate the cameras share {n}% of the first one's view (at 10 m), less than {m}%: not a stereo pair":
    "設定されている値では、2台のカメラが同時に見える範囲は1台目の視野の {n}% です(10 m 先)。{m}% に満たないので、ステレオの組として扱いません",

  // progress
  "{rest} (rigid scans)": "{rest}(スキャンは一瞬で撮ったものとして扱います)",
  "odometry + deskew pass {n} of up to {m}": "LiDAR の動きを計算し、ゆがみを補正しています({n} 回目、最大 {m} 回)",
  "odometry + gyro deskew pass for the lever arm": "位置を求めるため、ジャイロでゆがみを補正しながら動きを計算し直しています",
  "imu-lidar: rotation on {lidar} + {imu}": "imu-lidar: {lidar} と {imu} から向きを求めています",
  "imu-lidar: lever arm (translation) pass": "imu-lidar: 位置を求めています",
  "lidar-lidar: {reference} -> {target}": "lidar-lidar: {reference} → {target}",
  "{pair}: {image} + {other} (intrinsics: {source})": "{pair}: {image} と {other}(内部パラメーター: {source})",
  "camera-camera: {left} + {right}": "camera-camera: {left} と {right}",
  "radar-imu: {radar} + {imu}": "radar-imu: {radar} と {imu}",
  "vehicle pairs: LiDAR odometry on {topic}": "車体との組: {topic} から LiDAR の動きを計算中",
  "gnss-lidar: LiDAR odometry windows against the GNSS track": "gnss-lidar: LiDAR の動きを GNSS の軌跡と比べています",
  "gnss-lidar: lever-arm estimation": "gnss-lidar: アンテナの位置を求めています",
  "gnss-lidar: {gnss} against LiDAR odometry on {lidar}": "gnss-lidar: {gnss} を {lidar} の LiDAR の動きと比べています",
  "gnss-imu: composing gnss-lidar and imu-lidar for LiDAR {lidar}": "gnss-imu: LiDAR {lidar} の gnss-lidar と imu-lidar の結果を組み合わせています",
  "camera-lidar: drawing the overlay images": "camera-lidar: 重ね合わせの画像を描いています",
  "camera-lidar: refitting from the cross-beam edges alone (edge agreement)": "camera-lidar: 上下の縁だけで解き直して、結果が合うか確かめています",
  "angular-rate initial estimate": "角速度から最初の見積もりを求めています",
  "gyro-deskewed odometry segment": "ジャイロでゆがみを補正しながら動きを計算中",
  "rotation estimation": "向きを推定中",
  "lever-arm estimation": "位置を推定中",
  "map round {n} of up to {m}": "地図を作成中({n} 回目、最大 {m} 回)",
  "target scans ({topic})": "2台目のスキャンを処理中({topic})",
  "target clock offset profile (train blocks)": "2台目の時刻のずれを調べています",
  "replaying decoded scans from memory": "読み込み済みのスキャンを再利用しています",
  "reusing cached {name} estimate": "保存済みの {name} の推定値を再利用しています",
  "estimate: {n} pair(s) to estimate": "推定する組 {n} 個",
  "tracking every image ({rate})": "すべての画像で特徴点を追跡中({rate})",

  // the pages' worker
  "Reading the bag in place (nothing is uploaded)…": "bag をその場で読んでいます(外部には送信しません)…",
  "no rosbag2 data found: add metadata.yaml and the .db3/.mcap file, or one bare .mcap": "rosbag2 のデータが見つかりません。metadata.yaml と .db3/.mcap ファイル、または .mcap を1つ追加してください",
  "several storage files ({names}) without metadata.yaml: add the bag's metadata.yaml": "データのファイルが複数あります({names})。bag の metadata.yaml も追加してください",
  "calibration file does not exist: {path}": "キャリブレーションファイルがありません: {path}",
  "{path}: unrecognized calibration format (expected {formats})": "{path}: 対応していないキャリブレーションの形式です(使えるもの: {formats})",
});
