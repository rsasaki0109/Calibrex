// The IMU calibration page's Japanese (docs/app/index.html): the English text itself is the key
// (docs/app/i18n.js does the rest). CalibrexI18n.watch() finds these in the page, so its script stays
// in English. A key with markup is the whole content of an element.
// tools/test_check_i18n.mjs keeps the page and these in step.
CalibrexI18n.add({
  // header, introduction
  "Calibrex Browser Calibration": "Calibrex ブラウザで IMU を校正",
  "Check a bag": "bag をチェック",
  "Calibrate an IMU": "IMU の校正",
  "Simulate": "シミュレーター",
  "Get started": "はじめに",
  "Leaderboard": "ランキング",
  "Docs": "ドキュメント(英語)",
  "Calibrate an IMU against a sensor trajectory in your browser.": "センサーの軌跡を使って、ブラウザで IMU を校正。",
  'Estimates the rotation, clock offset, gyro bias, and lever arm between an IMU and a LiDAR (or any sensor with a TUM pose trajectory), with held-out evidence and a pass / warn / fail verdict. <a href="../benchmarks/mid360_imu_lidar/">How the method is validated</a>.':
    'IMU と LiDAR(または TUM 形式の軌跡があるセンサー)の間の向き、時刻のずれ、ジャイロのバイアス、位置を推定します。検証用に取り分けたデータで確かめ、pass / warn / fail で判定します。<a href="../benchmarks/mid360_imu_lidar/">この方法の検証結果(英語)</a>。',
  'Runs locally via <a href="https://pyodide.org">Pyodide</a>; your data never leaves this page.':
    'この端末の中だけで動きます(<a href="https://pyodide.org">Pyodide</a>)。データは外部に送信されません。',
  'Have a ROS 2 bag? <a href="check.html"><b>Plan <code>calibrex check</code> on it in the browser</b></a>.':
    'ROS 2 の bag がある場合は、<a href="check.html"><b>ブラウザで <code>calibrex check</code> を使えます</b></a>。',
  "<b>New here?</b> Run the full pipeline on a generated 120 s hand-held recording with known truth, no files needed.":
    "<b>初めての方へ</b> 真の値が分かっている、手持ちで動かした120秒の合成データで、ひととおり試せます。ファイルは要りません。",
  "Use a synthetic example": "合成データで試す",

  // inputs
  "Or calibrate your own recording": "自分の記録で校正する",
  "IMU CSV": "IMU の CSV",
  "<code>t, gx, gy, gz, ax, ay, az</code> — seconds, rad/s, m/s² or g": "<code>t, gx, gy, gz, ax, ay, az</code> — 単位は秒、rad/s、m/s² または g",
  "Sensor trajectory (TUM)": "センサーの軌跡(TUM 形式)",
  "<code>t x y z qx qy qz qw</code> — poses T_world_sensor, e.g. LiDAR odometry": "<code>t x y z qx qy qz qw</code> — 姿勢 T_world_sensor(LiDAR オドメトリなど)",
  "Acceleration unit": "加速度の単位",
  "Livox ROS drivers report g": "Livox の ROS ドライバーは g です",
  "Compare with the Livox MID360 design extrinsic": "Livox MID360 の設計値と比べる",
  "Rotation, clock offset, and gyro bias only (skip the lever arm)": "向き、時刻のずれ、ジャイロのバイアスだけを求める(位置は求めない)",
  "Calibrate": "校正する",
  "Loading Python…": "Python を読み込み中…",
  "Loading NumPy, SciPy, Pydantic, PyYAML…": "NumPy、SciPy、Pydantic、PyYAML を読み込み中…",
  "Ready.": "準備できました。",
  "Choose an IMU CSV and a trajectory first, or use the synthetic example.": "先に IMU の CSV と軌跡を選ぶか、合成データで試してください。",
  "Generating a synthetic hand-held recording (120 s, IMU at 200 Hz, poses at 10 Hz)…": "手持ちで動かした合成データを作成中…(120 秒、IMU 200 Hz、姿勢 10 Hz)",

  // results
  "Results": "結果",
  "Synthetic truth: rotation (0.8, -1.5, 2.0) deg, lever arm (11.0, 23.0, -44.0) mm, dt 12 ms, gyro bias (0.004, -0.002, 0.003) rad/s.":
    "合成データの真の値: 向き (0.8, -1.5, 2.0) deg、位置 (11.0, 23.0, -44.0) mm、dt 12 ms、ジャイロのバイアス (0.004, -0.002, 0.003) rad/s。",
  "Rotation, clock offset, gyro bias": "向き、時刻のずれ、ジャイロのバイアス",
  "Lever arm": "位置(レバーアーム)",
  "Quantity": "項目",
  "Axis": "軸",
  "Estimate": "推定値",
  "Std": "標準偏差",
  "Status": "状態",
  "Held-out control": "わざとずらしたときの検出",
  "estimated": "推定できた",
  "unobservable": "分からない",
  "detected": "検出できた",
  "not detected": "検出できない",
  "Extrinsic": "取り付け値",
  "T_lidar_imu maps IMU-frame vectors into the trajectory's sensor frame; the clock offset is <code>t_imu = t_sensor + dt</code>.":
    "T_lidar_imu は、IMU の座標を、軌跡のセンサーの座標に変換します。時刻のずれは <code>t_imu = t_sensor + dt</code> です。",
  "No extrinsic: the rotation could not be solved.": "取り付け値はありません。向きを求められませんでした。",
  "Download rotation artifact (YAML)": "向きの結果(YAML)を保存",
  "Download lever-arm artifact (YAML)": "位置の結果(YAML)を保存",
  "The artifacts are schema-valid <code>slac.imu_lidar_rotation/v0.1</code> and <code>slac.imu_lidar_translation/v0.1</code> files with provenance; check them with <code>calibrex validate</code>.":
    "保存されるのは、来歴の入った <code>slac.imu_lidar_rotation/v0.1</code> と <code>slac.imu_lidar_translation/v0.1</code> 形式のファイルです。<code>calibrex validate</code> で検証できます。",
  "every rotation axis is estimated and held-out windows detect every control": "向きの3軸すべてを推定でき、わざとずらした値も、検証用に取り分けたデータですべて見分けられました",
  "every lever-arm axis is estimated and held-out windows detect every control": "位置の3軸すべてを推定でき、わざとずらした値も、検証用に取り分けたデータですべて見分けられました",
  "too few held-out rate intervals; holdout evidence is missing": "検証用に取り分けた角速度の区間が少なすぎて、確かめられません",
  "too few held-out scans; holdout evidence is missing": "検証用に取り分けたスキャンが少なすぎて、確かめられません",
});

// Texts with values in them.
CalibrexI18n.addSentences({
  "Installing Calibrex {version}…": "Calibrex {version} をインストール中…",
  "Failed to load: {rest}": "読み込めませんでした: {rest}",
  "Calibrating {name} (this can take a minute)…": "{name} を校正中…(1分ほどかかることがあります)",
  "Done in {n} s.": "完了しました({n} 秒)。",
  "Error: {rest}": "エラー: {rest}",
  "PythonError: {rest}": "{rest}",
  "ValueError: {rest}": "{rest}",
  "{what} line {n}: non-numeric value": "{what} の {n} 行目に、数値ではない値があります",
  "{what} line {n}: expected {m} columns, got {k}": "{what} の {n} 行目は {k} 列です({m} 列必要です)",
  "{what} has fewer than two samples": "{what} のデータが2行未満です",
  "{what} contains non-finite values": "{what} に、無限大や NaN が含まれています",
  "trajectory contains a zero quaternion": "軌跡に、すべて0のクォータニオンがあります",
  "the trajectory yields {n} windows of {m} s; at least 3 are needed": "軌跡から {m} 秒の区間が {n} 個しか取れません(少なくとも 3 個必要です)",
  "not constrained by the data, so not calibrated: {names}": "データから絞り込めないため、校正していない項目: {names}",
  "{axis} is reported as estimated but a known-bad {amount} shift is not detected on held-out windows (delta chi-square {n})":
    "{axis} は推定できましたが、わざと {amount} ずらしても、検証用に取り分けたデータで見分けられませんでした(カイ二乗の差 {n})",
  "held-out median rate residual {n} rad/s exceeds three times the training residual {m} rad/s":
    "検証用データでの角速度の残差の中央値 {n} rad/s が、当てはめ用データでの {m} rad/s の3倍を超えています",
  "held-out median position residual {n} mm exceeds three times the training residual {m} mm":
    "検証用データでの位置の残差の中央値 {n} mm が、当てはめ用データでの {m} mm の3倍を超えています",
});
