// The Japanese of the progress lines of calibrex check and of the texts of the pages' Python worker. A
// {placeholder} takes any text, {n}, {m} and {k} a number; {rest} is translated in turn. Any other
// text is shown as it was written. The reasons and notes of a verdict are in check-reasons-ja.js, which
// the HTML reports share.
CalibrexI18n.addSentences({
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
