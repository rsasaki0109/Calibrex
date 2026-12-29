// The simulator's languages. The page is written in English; the English text itself is the key to
// its Japanese here, so a page without this file still reads. tools/test_sim_i18n.mjs keeps the two
// in step: every text the page shows has a Japanese one, with the same {placeholders}.
//
// Sentences written by calibrex check (reasons, notes, progress) come from Python in English. The
// ones the simulator can meet are in CHECK_JA as templates; any other is shown as it was written.
(function () {
  "use strict";
  const JA = {
    // header, settings
    "Check a bag": "bag をチェック",
    "Calibrate an IMU": "IMU の校正",
    "Simulate": "シミュレーター",
    "Get started": "はじめに",
    "Docs": "ドキュメント(英語)",
    "Calibrex Calibration Simulator": "Calibrex キャリブレーションシミュレーター",
    "Break the calibration. Watch the check catch it.": "キャリブレーションをずらして、チェックが見つけるか試す",
    "Pick a simulated sensor pair, turn or shift the deployed mounting away from the truth, shorten the recording, add noise or change the motion, then run the real <code>calibrex check</code> on it. It runs here under Pyodide; nothing is uploaded.":
      "シミュレーションのセンサーの組を選び、設定されている取り付け値を真の値からずらしたり、記録を短くしたり、ノイズや動きを変えたりして、本物の <code>calibrex check</code> を実行できます。すべてこのブラウザの中(Pyodide)で動き、データは外部に送信されません。",
    "Settings": "設定",
    "Sensor pair": "センサーの組",
    "Presets": "設定の例",
    "IMU + 4D radar": "IMU と 4D レーダー",
    "IMU + radar": "IMU とレーダー",
    "Two LiDARs": "LiDAR 2台",
    "Camera + LiDAR": "カメラと LiDAR",
    "Second LiDAR": "2台目の LiDAR",
    "Spinning, 16 beams": "回転式、16ビーム",
    "Solid-state, 70° view": "ソリッドステート、視野70°",
    "Place": "場所",
    "Furnished room": "家具のある部屋",
    "Empty 80 m corridor": "何もない80 m の廊下",
    "One scan takes": "1スキャンにかかる時間",
    "No time (a snapshot)": "0秒(一瞬で撮る)",
    "0.1 s, with point times": "0.1秒(点ごとの時刻つき)",
    "Sweep correction": "スキャン中の動きの補正",
    "Odometry only": "オドメトリだけ",
    "Every point": "すべての点",
    "Deployed calibration error": "設定されている値のずれ",
    "Roll error": "roll のずれ",
    "Pitch error": "pitch のずれ",
    "Yaw error": "yaw のずれ",
    "x shift": "x のずれ",
    "y shift": "y のずれ",
    "z shift": "z のずれ",
    "Recording": "記録",
    "Length": "長さ",
    "Motion": "動きの大きさ",
    "Radar Doppler noise": "レーダーの速度ノイズ",
    "LiDAR range noise": "LiDAR の距離ノイズ",
    "Clock offset": "時刻のずれ",
    "Random seed": "乱数の種",
    "Copy link": "リンクをコピー",
    "Copied": "コピーしました",
    "Copy this link: {url}": "このリンクをコピーしてください: {url}",
    "The link opens these settings and runs the check.": "リンクを開くと、この設定でチェックを実行します。",

    // presets
    "Correct": "正しい値",
    "Small error": "小さなずれ",
    "Too short": "記録が短い",
    "Barely moving": "ほとんど動かない",
    "Noisy radar": "レーダーのノイズ大",
    "Noisy LiDAR": "LiDAR のノイズ大",
    "Level rig": "水平のまま",
    "Pitch 2°": "pitch 2°",
    "Pitch 4°": "pitch 4°",
    "Pitch 10°": "pitch 10°",
    "Roll 3°": "roll 3°",
    "Yaw 8°": "yaw 8°",
    "Shift 5 cm": "位置 5 cm",
    "Clock 50 ms off": "時刻 50 ms ずれ",
    "Clock 100 ms off, short": "時刻 100 ms ずれ、短い記録",
    "Clock 50 ms off, long": "時刻 50 ms ずれ、長い記録",

    // notes of each pair
    "The rig of <code>calibrex demo check</code>: a hand-held IMU and a 4D radar measuring Doppler velocity. Rotation only: this pair fits the lever arm as a nuisance and does not judge it.":
      "<code>calibrex demo check</code> と同じ、手持ちの IMU と、ドップラー速度を測る 4D レーダーです。判定するのは向きだけです。位置の差は計算の中で一緒に求めますが、判定はしません。",
    "About the radar's axes.": "レーダーの軸まわりの回転です。",
    "The radar-IMU check needs at least five 10 s windows.": "この組のチェックには、10秒の区間が少なくとも5個必要です。",
    "A radar scan stamped t was really taken this much later. The check estimates this offset itself and allows for it.":
      "時刻 t と記録されたレーダーのスキャンが、実際にはこれだけ後に撮られた、という設定です。チェックはこのずれを自分で推定し、差し引いて計算します。",
    "Scale of the hand-held rotation and movement; 1× is the demo.": "手持ちの回転と移動の大きさです。1× がデモと同じです。",
    "The simulated rig moving along its path: an IMU chip and a 4D radar on a mounting bar (drawn enlarged), the radar's field of view in teal, and in dashed red where the deployed calibration says the radar points. Both arrows are the same radar measurement, turned into the world with the true mounting (teal) and with the deployed one (red): the angle between them is the calibration error as the data sees it. It shrinks to zero whenever the rig moves along the error's rotation axis, which is why the check needs varied motion.":
      "シミュレーションの装置が動く様子です。取り付けバーに IMU と 4D レーダーが載っています(大きめに描いています)。青緑はレーダーの視野、赤の破線は、設定されている値ではレーダーが向いているはずの方向です。2本の矢印は同じレーダーの測定値を、真の取り付け値(青緑)と設定されている値(赤)で世界座標に変換したものです。矢印の間の角度が、データから見えるキャリブレーションのずれです。ずれの回転軸に沿って動いている間はこの角度が0になるため、チェックにはいろいろな向きの動きが必要です。",
    "A 16-beam spinning LiDAR and a second LiDAR on a hand-held rig in a furnished room, ray-cast at 10 Hz. The second is another spinning one, or a solid-state LiDAR looking forward through a 70° cone with a Livox-like rosette scan that fills in differently each scan. Rotation and translation are both judged; the scans are rigid snapshots, so the check uses its rigid-scan floors (0.5° and 3 cm). On a short recording the solid-state LiDAR's narrow view leaves pitch too loosely constrained to judge (40 s is enough). In the empty corridor nothing marks a shift along it, so the check leaves x unjudged rather than guess; with the solid-state LiDAR facing the near wall it sees too little to give a verdict at all.":
      "手持ちの装置に16ビームの回転式 LiDAR と2台目の LiDAR を載せ、家具のある部屋を毎秒10回スキャンします。2台目は、同じ回転式か、前方70°を Livox に似た花模様で走査するソリッドステート式(スキャンごとに当たる場所が変わる)です。向きと位置の両方を判定します。スキャンは一瞬で撮ったものとして扱うので、許容範囲の下限は 0.5° と 3 cm です。短い記録では、ソリッドステート式の狭い視野だと pitch が絞り込めず、判定できません(40秒あれば足ります)。何もない廊下では、廊下に沿ったずれの手がかりがないため、推測せずに x を判定なしにします。ソリッドステート式が近くの壁を向いていると、見える範囲が狭すぎて、判定そのものができません。",
    "About and along the first LiDAR's axes, the axes the check reports.": "1台目の LiDAR の軸まわりの回転と、軸に沿った移動です。チェックの結果も同じ軸で表します。",
    "Each scan is ray-cast and registered here in the browser: 20 s takes several seconds.": "スキャンの作成も位置合わせもこのブラウザで行います。20秒の記録で数秒かかります。",
    "A scan of the second LiDAR stamped t was really taken this much later. This check's axes trust the stamps, and it reports the offset it sees next to them: on a longer recording an offset blurs the axes until they can no longer be judged, and on a short one, where the rig turns mostly one way, it can pass for a mounting error.":
      "時刻 t と記録された2台目のスキャンが、実際にはこれだけ後に撮られた、という設定です。この組の各軸は記録された時刻を信じて計算し、見つけた時刻のずれは別に報告します。長い記録では、時刻がずれていると軸の値がぼやけて判定できなくなります。装置がほぼ一方向にしか回らない短い記録では、取り付けのずれに見えてしまうことがあります。",
    "Scale of the rig's roll and pitch sway; it walks the room turning about the vertical, or walks up and down the corridor facing along it.":
      "装置の roll と pitch の揺れの大きさです。部屋では向きを変えながら歩き回り、廊下では廊下の方向を向いたまま往復します。",
    "Both LiDARs at real size in the room they scan, with the clouds of the latest keyframe: the first LiDAR's scan in grey, and the second LiDAR's scan placed with the true extrinsic (teal) and with the deployed one (red). A wrong extrinsic shows as doubled walls; the dashed red outline is where the deployed extrinsic puts the second LiDAR, and for a solid-state one the teal cone is its field of view (dashed red: where the deployed extrinsic says it looks).":
      "2台の LiDAR(実寸)と、スキャンしている部屋です。点群は直近のキーフレームのもので、灰色が1台目、青緑が真の値で重ねた2台目、赤が設定されている値で重ねた2台目です。値が間違っていると、壁が二重に見えます。赤の破線の輪郭は、設定されている値での2台目の位置です。ソリッドステート式では、青緑の円すいが視野です(赤の破線は、設定されている値で向いているはずの方向)。",
    "A camera and a 32-beam LiDAR on a hand-held rig walking a hall of pillars and crates, one image and scan a second. The check aligns the LiDAR's depth edges with the image's edges. Rotation only: edge alignment sees translation too weakly to judge it.":
      "カメラと32ビームの LiDAR を載せた手持ちの装置で、柱と木箱のあるホールを歩きます。画像とスキャンは毎秒1枚ずつです。チェックは、LiDAR の距離が急に変わる縁と、画像の輪郭を重ね合わせます。判定するのは向きだけです。この方法では位置のずれがはっきり見えないため、位置は判定しません。",
    "About the camera's optical axes: roll about x (right), pitch about y (down), yaw about z (forward). The edge search starts at the deployed value: a turn of many degrees can leave it with no trusted estimate (inconclusive, not a pass).":
      "カメラの光学座標系の軸まわりです。roll は x(右)、pitch は y(下)、yaw は z(前)のまわりです。輪郭の重ね合わせは設定されている値から探し始めるので、大きな角度でずらすと、信頼できる推定値が得られないことがあります(判定不能であり、合格ではありません)。",
    "One image and scan a second; the edge alignment needs at least eight.": "画像とスキャンは毎秒1枚です。重ね合わせには少なくとも8枚必要です。",
    "A LiDAR scan stamped t was really taken this much later than the image. This check trusts the stamps: even tens of milliseconds can leave it without a verdict on a moving rig.":
      "時刻 t と記録された LiDAR のスキャンが、実際には画像よりこれだけ後に撮られた、という設定です。このチェックは記録された時刻を信じるので、動いている装置では数十ミリ秒のずれでも判定できなくなることがあります。",
    "Scale of the rig's roll and pitch sway; it always walks the aisle and looks from side to side.": "装置の roll と pitch の揺れの大きさです。通路を歩き、左右を見回す動きは変わりません。",
    "The camera and the LiDAR at real size in the hall, with the scan of the latest keyframe. The teal pyramid is the camera's view with the true extrinsic, the dashed red one where the deployed extrinsic says it looks. Below, the camera image with the scan projected into it (faint) and the scan's depth edges, the points the check scores: with the true extrinsic (teal) they sit on the image's outlines, with a wrong one (red) they slide off, and that misfit is what the check measures.":
      "ホールの中のカメラと LiDAR(実寸)と、直近のキーフレームのスキャンです。青緑の四角すいは真の値でのカメラの視野、赤の破線は設定されている値での視野です。下のカメラ画像には、スキャン(薄い点)と、その中で距離が急に変わる縁の点を重ねています。チェックが採点に使うのは、この縁の点です。真の値(青緑)なら画像の輪郭に乗り、間違った値(赤)では輪郭から外れます。チェックが測るのは、この外れ具合です。",

    // running
    "Run check": "チェックを実行",
    "Running…": "実行中…",
    "Loading Python…": "Python を読み込み中…",
    "Loading Python… then an example run": "Python を読み込み中…(続けて例を実行)",
    "Loading Python… then the link's check": "Python を読み込み中…(続けてリンクのチェックを実行)",
    "Loading Python… then the link's sweep": "Python を読み込み中…(続けてリンクの連続チェックを実行)",
    "Calibrex {version} ready.": "Calibrex {version} の準備ができました。",
    "check: running {label}…": "check: {label} を実行中…",
    "Failed: {error}": "失敗しました: {error}",
    "Example: a {deg}° pitch error in the camera's deployed mounting, done in {seconds} s. Change any setting and press Run check.":
      "例: カメラの設定値を pitch で {deg}° ずらしました({seconds} 秒で完了)。設定を変えて「チェックを実行」を押してみてください。",
    "Done in {seconds} s.": "{seconds} 秒で完了しました。",
    "Ray-casting both LiDARs and writing their bag…": "2台の LiDAR のスキャンを作り、bag に書き込み中…",
    "Rendering the camera, ray-casting the LiDAR and writing their bag…": "カメラ画像と LiDAR のスキャンを作り、bag に書き込み中…",
    "Simulating the rig and writing its bag…": "装置の動きをシミュレーションし、bag に書き込み中…",
    "Settings loaded from the link; press Run check when this run ends.": "リンクの設定を読み込みました。いまの実行が終わったら「チェックを実行」を押してください。",
    "Settings loaded from the link; press Run sweep when this run ends.": "リンクの設定を読み込みました。いまの実行が終わったら「連続チェックを実行」を押してください。",

    // result
    "Result": "結果",
    "Choose settings and press <b>Run check</b>.": "設定を選んで<b>「チェックを実行」</b>を押してください。",
    " and {cm} cm": "、{cm} cm",
    " · {share} axes": " · {share} 軸",
    "{error} in {axis} (tolerance {tolerance})": "{axis} で {error}(許容範囲 {tolerance})",
    "{error} in {axis}": "{axis} で {error}",
    "<b>✓ Caught it.</b> The deployed calibration was off by {errors}, and the check flagged it: {verdict} is the right answer here.":
      "<b>✓ 見つけました。</b>設定されている値は {errors} ずれていて、チェックはそれを指摘しました。{verdict} が正しい答えです。",
    "<b>✓ Right call.</b> The injected error is within every judged axis's tolerance, and the check passed it.":
      "<b>✓ 正しい判定です。</b>加えたずれは、判定したどの軸でも許容範囲内で、チェックは合格にしました。",
    "<b>✓ Right call.</b> No error was injected, and the check passed it.": "<b>✓ 正しい判定です。</b>ずれは加えておらず、チェックは合格にしました。",
    "<b>✗ Missed.</b> The deployed calibration was off by {errors}, but the check passed it.":
      "<b>✗ 見逃しました。</b>設定されている値は {errors} ずれていましたが、チェックは合格にしました。",
    "<b>! Stricter than the truth.</b> The injected error is within every judged axis's tolerance, but the measured difference went over it on {axes}.":
      "<b>! 実際より厳しい判定です。</b>加えたずれは、判定したどの軸でも許容範囲内ですが、測った差は {axes} で許容範囲を超えました。",
    "<b>– Not judged where the error is.</b> The deployed calibration was off by {errors}, an axis this recording cannot see, so the check left it unjudged: its pass covers only {axes}.":
      "<b>– ずれのある軸は判定していません。</b>設定されている値は {errors} ずれていましたが、この記録ではその軸が見えないため、判定なしにしました。合格と言えるのは {axes} だけです。",
    "<b>– No verdict.</b> The check declined to judge rather than pass a calibration it could not see: inconclusive is never a pass. The injected error was {total} in total.":
      "<b>– 判定不能。</b>確かめられないキャリブレーションを合格にせず、判定を控えました。inconclusive は合格ではありません。加えたずれは全体で {total} でした。",
    "Every judged axis is within tolerance of what the recording itself says.": "判定したすべての軸で、記録データから求めた値との差が許容範囲内です。",
    "At least one axis is beyond its tolerance, but within twice it.": "許容範囲を超えた軸がありますが、2倍以内です。",
    "At least one axis is beyond twice its tolerance: the deployed calibration disagrees with the recording.": "許容範囲の2倍を超えた軸があります。設定されている値は、記録データと合っていません。",
    "The recording could not judge the calibration. Inconclusive is not a pass.": "この記録では、キャリブレーションを判定できませんでした。inconclusive は合格ではありません。",
    "<b>Not judged: {axes}.</b>": "<b>判定なし: {axes}。</b>",
    "injected error: {total} in total.": "加えたずれ: 全体で {total}",
    "✓ as the truth says": "✓ 真の値のとおり",
    "the injected error alone is a {verdict}": "加えたずれだけなら {verdict}",
    "injected {injected} · measured {measured} · tolerance {tolerance}": "加えたずれ {injected} · 測った差 {measured} · 許容範囲 {tolerance}",
    "{axis}: injected {injected}, check measured {measured}, tolerance {tolerance}": "{axis}: 加えたずれ {injected}、チェックが測った差 {measured}、許容範囲 {tolerance}",
    "pass (within tolerance)": "pass(許容範囲内)",
    "warn (within twice it)": "warn(許容範囲の2倍以内)",
    "injected error (truth)": "加えたずれ(真の値)",
    "check's measured difference ± 1σ": "チェックが測った差 ± 1σ",
    "<b>Why no verdict:</b>": "<b>判定できない理由:</b>",
    "<b>Not judged on this recording</b>: the verdict does not cover it": "<b>この記録では判定できなかった軸</b>(判定の対象外)",
    "<b>Not judged by this pair</b> (by design, not an error)": "<b>この組では判定しない軸</b>(仕様です。エラーではありません)",
    "Download check report (HTML)": "チェックのレポート(HTML、英語)を保存",
    "Download result JSON": "結果の JSON を保存",
    "Download deployed frames.yaml": "設定されている値の frames.yaml を保存",
    "calibrex check output": "calibrex check の出力(英語)",

    // the clocks and the sweeps
    "Clock offset: true {true} ms, estimated {estimated} ± {std} ms (estimated; reported, not judged).": "時刻のずれ: 真の値 {true} ms、推定 {estimated} ± {std} ms(報告だけで、判定はしません)。",
    "Clock offset: true {true} ms, estimated {estimated} ± {std} ms (unobservable; reported, not judged).":
      "時刻のずれ: 真の値 {true} ms、推定 {estimated} ± {std} ms(この記録ではよく分かりません。報告だけで、判定はしません)。",
    "<b>What check says:</b> {note}.": "<b>チェックの説明:</b> {note}。",
    "<b>The clocks are {ms} ms apart</b>, and this pair's axes trust the stamps.": "<b>時計が {ms} ms ずれています。</b>この組の各軸は、記録された時刻を信じて計算します。",
    "The mounting is within tolerance, so the flag above can be the offset passing for a mounting error.": "取り付け値は許容範囲内なので、上の指摘は、時刻のずれが取り付けのずれに見えたものかもしれません。",
    "The offset can be what left {axes} unjudged.": "{axes} を判定できなかったのは、時刻のずれのせいかもしれません。",
    "The offset can be what made the estimate fail its own held-out check.": "推定値が自己診断に通らなかったのは、時刻のずれのせいかもしれません。",
    "Every axis is still judged, but the measured differences above include whatever the offset adds.": "すべての軸を判定できていますが、上の測った差には、時刻のずれの影響も含まれています。",
    "Set it to 0 to compare.": "0 にして比べてみてください。",
    "not judged": "判定なし",
    "<b>Sweep correction</b>: how far the estimate is from the truth on this recording.": "<b>スキャン中の動きの補正</b>: この記録で、推定値が真の値からどれだけ離れているか。",
    "Run the same recording with odometry only": "同じ記録を、オドメトリだけの補正で実行",
    "Run the same recording with every point corrected": "同じ記録を、すべての点を補正して実行",
    'The simulator knows every pose and point time. On <a href="../benchmarks/grand_tour_lidar_lidar_dev/#post-hoc-checks-sweep-correction-and-clock-note">five real recordings</a> the gain was small, so correcting every point stays an option: <code>--lidar-lidar-deskew both</code>.':
      'シミュレーターでは、すべての姿勢と点の時刻が分かっています。<a href="../benchmarks/grand_tour_lidar_lidar_dev/#post-hoc-checks-sweep-correction-and-clock-note">実際の記録5本</a>では改善が小さかったため、すべての点の補正は選択式(<code>--lidar-lidar-deskew both</code>)のままにしています。',

    // sweep
    "Sweep": "連続チェック",
    "Sweep an error": "ずれを少しずつ変えて連続チェック",
    "Run the check at evenly spaced errors on one axis, or on a grid of two, from zero up to a limit, keeping every other setting above. The recording is simulated once and reused, so only the deployed calibration changes.":
      "1つの軸のずれ(または2つの軸の組み合わせ)を、0 から上限まで等間隔に変えながらチェックします。ほかの設定は上のままです。記録は一度だけ作って使い回すので、変わるのは設定されている値だけです。",
    "Axis": "軸",
    "up to": "上限",
    "and": "と",
    "— (one axis)": "—(1軸だけ)",
    "Steps": "段階",
    "{n} runs": "{n} 回",
    "{n} × {n} = {all} runs": "{n} × {n} = {all} 回",
    "Run sweep": "連続チェックを実行",
    "Stop": "停止",
    "Set a sweep limit above zero.": "上限には 0 より大きい値を入れてください。",
    "Set both sweep limits above zero.": "上限には、どちらも 0 より大きい値を入れてください。",
    "Sweep: {at} ({n} of {all})…": "連続チェック: {at}({all} 回中 {n} 回目)…",
    "Sweep failed: {error}": "連続チェックに失敗しました: {error}",
    "Sweep stopped: {n} run(s) in {seconds} s.": "連続チェックを停止しました({n} 回、{seconds} 秒)。",
    "Sweep done: {n} run(s) in {seconds} s.": "連続チェックが完了しました({n} 回、{seconds} 秒)。",
    "✓ {right} of {all} right": "✓ {all} 回中 {right} 回が正しい判定",
    "✗ {n} missed": "✗ 見逃し {n} 回",
    "! {n} stricter than the truth": "! 実際より厳しい判定 {n} 回",
    "– {n} without a verdict": "– 判定不能 {n} 回",
    "– {n} with the error on an unjudged axis": "– ずれのある軸が判定なし {n} 回",
    "✓ the verdict is right: an injected error beyond tolerance was flagged, or one within it passed · ✗ missed · ! stricter than the truth · hover a cell or step for the measurements":
      "✓ 正しい判定(許容範囲を超えるずれを指摘したか、範囲内のずれを合格にした) · ✗ 見逃し · ! 実際より厳しい判定 · マス目や点にカーソルを合わせると測定値が出ます",
    "{n} of {all} run(s)": "{all} 回中 {n} 回",
    "<b>{axis}</b> swept over {n} of {all} step(s)": "<b>{axis}</b> を {all} 段階中 {n} 段階まで実行",
    "tolerance {tolerance}": "許容範囲 {tolerance}",
    "first warn at {error}": "最初の warn は {error}",
    "first fail at {error}": "最初の fail は {error}",
    "first not judged at {error}": "最初の判定なしは {error}",
    "Injected": "加えたずれ",
    "Measured ± 1σ": "測った差 ± 1σ",
    "Verdict": "判定",
    "vs truth": "真の値と比べて",
    "{axis} measured": "{axis} の測った差",
    "measured {value}, {status}": "測った差 {value}、{status}",
    "verdict: {verdict} ({grade})": "判定: {verdict}({grade})",
    "injected {axis} error ({unit})": "加えた {axis} のずれ({unit})",
    "measured ({unit})": "測った差({unit})",
    "Verdict for each pair of injected {x} and {y} errors": "加えた {x} と {y} のずれの組み合わせごとの判定",
    "Measured {axis} difference against the injected error": "加えたずれに対する、測った {axis} の差",
    "not judged (n/j)": "判定なし(n/j)",
    "still to run": "これから実行",
    "pass band": "pass の範囲",
    "warn band": "warn の範囲",
    "truth (measured = injected)": "真の値(測った差 = 加えたずれ)",
    "step, coloured by the axis's status": "各段階(色はその軸の判定)",
    "caught the injected error": "ずれを見つけた",
    "rightly passed": "正しく合格",
    "missed the injected error": "ずれを見逃した",
    "stricter than the truth": "実際より厳しい",
    "no verdict": "判定不能",
    "error on an unjudged axis": "ずれのある軸が判定なし",

    // runs
    "Runs": "実行の一覧",
    "Each run is listed here, so you can compare settings. Click a row to load its settings.": "実行するたびにここに並ぶので、設定を比べられます。行をクリックすると、その設定を読み込みます。",
    "Pair": "組",
    "Error": "ずれ",
    "Noise": "ノイズ",
    "solid-state": "ソリッドステート",
    "corridor": "廊下",
    "0.1 s sweeps": "0.1秒のスキャン",
    "0.1 s sweeps, corrected": "0.1秒のスキャン、補正あり",
    " · clock {ms} ms": " · 時刻 {ms} ms",

    // 3D view
    "3D view": "3D 表示",
    "3D view of the simulated rig": "シミュレーションの装置の 3D 表示",
    "Play or pause": "再生・一時停止",
    "Time in the recording": "記録の中の時刻",
    "Playback speed": "再生速度",
    "The camera image with the LiDAR scan projected into it": "LiDAR のスキャンを重ねたカメラ画像",
    "How far apart the two placements are over the recording": "2つの置き方の差の、記録を通した変化",
    "Follow the rig": "装置を追う",
    "Auto camera": "自動カメラ",
    "Night view": "夜間表示",
    "Full screen": "全画面",
    "Exit full screen": "全画面を終了",
    "Run a check to see the rig in 3D.": "チェックを実行すると、装置を 3D で表示します。",
    "Preview · dashed red: the deployed mounting the sliders set": "プレビュー · 赤の破線: スライダーで設定した取り付け",
    "run the check to simulate the recording": "チェックを実行すると、記録をシミュレーションします",
    "radar velocity, true mounting": "レーダーの速度(真の取り付け)",
    "radar velocity, deployed mounting": "レーダーの速度(設定されている取り付け)",
    "radar at the deployed mounting": "設定されている取り付けでのレーダー",
    "radar field of view": "レーダーの視野",
    "radar field of view, true mounting": "レーダーの視野(真の取り付け)",
    "radar and its field of view at the deployed mounting": "設定されている取り付けでのレーダーと視野",
    "first LiDAR's scan": "1台目のスキャン",
    "second LiDAR's scan, true extrinsic": "2台目のスキャン(真の値)",
    "second LiDAR's scan, deployed extrinsic": "2台目のスキャン(設定されている値)",
    "second LiDAR at the deployed extrinsic": "設定されている値での2台目の LiDAR",
    "solid-state LiDAR's field of view (dashed red: deployed)": "ソリッドステート LiDAR の視野(赤の破線: 設定されている値)",
    "LiDAR scan": "LiDAR のスキャン",
    ", coloured by height": "(色は高さ)",
    "camera view, true extrinsic": "カメラの視野(真の値)",
    "camera view, deployed extrinsic": "カメラの視野(設定されている値)",
    "Image: {teal} the scan's depth edges projected with the true extrinsic, {red} with the deployed one": "画像: スキャンの縁の点を重ねた位置。{teal} 真の値、{red} 設定されている値",
    "axes · drag to orbit, scroll to zoom": "軸 · ドラッグで回転、スクロールで拡大",
    "t = {t} s · radar speed {speed} m/s": "t = {t} s · レーダーの速さ {speed} m/s",
    "angle between the arrows <b>{angle}°</b>": "矢印の間の角度 <b>{angle}°</b>",
    "sensors and lever arm drawn ×{k}": "センサーと間隔は {k} 倍に拡大",
    "t = {t} s · clouds of the scan at {at} s": "t = {t} s · 点群は {at} s のスキャン",
    "deployed extrinsic moves the second LiDAR's points by <b>{cm} cm</b> (mean)": "設定されている値だと、2台目の点が平均 <b>{cm} cm</b> ずれます",
    "sensors at real size": "センサーは実寸",
    "t = {t} s · image and scan at {at} s": "t = {t} s · 画像とスキャンは {at} s",
    "deployed extrinsic moves the edges by <b>{px} px</b> (mean)": "設定されている値だと、縁の点が平均 <b>{px} px</b> ずれます",
    "sensors at real size; camera axes: z forward": "センサーは実寸。カメラの軸は z が前",
    "camera image at {t} s · LiDAR scan (faint) and its depth edges projected into it": "{t} s のカメラ画像 · LiDAR のスキャン(薄い点)と縁の点を重ねたもの",
    "angle between the arrows (0 – {max}°) over the recording": "矢印の間の角度(0 – {max}°)の、記録を通した変化",
    "how far the deployed extrinsic moves the second LiDAR's points (0 – {max} cm, mean per keyframe)": "設定されている値で2台目の点がずれる量(0 – {max} cm、キーフレームごとの平均)",
    "edge points moved by the deployed extrinsic (0 – {max} px, mean per keyframe)": "設定されている値で縁の点がずれる量(0 – {max} px、キーフレームごとの平均)",
  };

  // Sentences of calibrex check and of the page's worker. A {placeholder} takes any text; {rest...}
  // is translated in turn. {axes} of the first one repeats the list the page shows below it.
  const CHECK_JA = {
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
  };
  const plain = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const RULES = Object.entries(CHECK_JA).map(([en, ja]) => ({
    names: [...en.matchAll(/\{(\w+)\}/g)].map((m) => m[1]), ja,
    pattern: new RegExp("^" + en.split(/\{\w+\}/).map(plain).join("([\\s\\S]+?)") + "$"),
  }));

  const KEY = "calibrex-sim-lang", LANGS = ["en", "ja"];
  // The language: ?lang= of the link, else the reader's last choice, else the browser's own.
  function firstLanguage() {
    if (typeof location === "undefined") return "en";
    const asked = new URLSearchParams(location.search).get("lang");
    if (LANGS.includes(asked)) return asked;
    let kept = null;
    try { kept = localStorage.getItem(KEY); } catch { /* storage is off */ }
    if (LANGS.includes(kept)) return kept;
    return /^ja\b/i.test(navigator.language || "") ? "ja" : "en";
  }

  const squeeze = (text) => text.replace(/\s+/g, " ").trim();
  const originals = new WeakMap();  // element -> its English, as written in the page
  const I18n = {
    JA, CHECK_JA,
    lang: firstLanguage(),
    tr(text, values = {}) {
      const found = I18n.lang === "ja" && Object.hasOwn(JA, text) ? JA[text] : text;
      return found.replace(/\{(\w+)\}/g, (whole, name) => (name in values ? values[name] : whole));
    },
    trText(text) {
      if (I18n.lang !== "ja") return text;
      for (const rule of RULES) {
        const match = rule.pattern.exec(text);
        if (!match) continue;
        const values = Object.fromEntries(rule.names.map((name, i) => [name, name === "rest" ? I18n.trText(match[i + 1]) : match[i + 1]]));
        return rule.ja.replace(/\{(\w+)\}/g, (_, name) => values[name]);
      }
      return text;
    },
    // The reader's choice: kept on this device, and in the address so that a copied link has it.
    choose(lang) {
      if (!LANGS.includes(lang)) return;
      I18n.lang = lang;
      try { localStorage.setItem(KEY, lang); } catch { /* storage is off */ }
      const url = new URL(location.href);
      url.searchParams.set("lang", lang);
      history.replaceState(null, "", url);
    },
    // The texts written in the page itself: contents of [data-i18n], labels of [data-i18n-aria].
    page(root = document) {
      document.documentElement.lang = I18n.lang;
      const original = (el, kind, read) => {
        const kept = originals.get(el) || {};
        if (!(kind in kept)) { kept[kind] = squeeze(read()); originals.set(el, kept); }
        return I18n.tr(kept[kind]);
      };
      document.title = original(document.documentElement, "title", () => document.title);
      for (const el of root.querySelectorAll("[data-i18n]")) el.innerHTML = original(el, "html", () => el.innerHTML);
      for (const el of root.querySelectorAll("[data-i18n-aria]")) el.setAttribute("aria-label", original(el, "aria", () => el.getAttribute("aria-label")));
    },
  };
  window.CalibrexI18n = I18n;
})();
