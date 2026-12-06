"use client";

import { useEffect, useMemo, useRef, useState, type ChangeEvent, type ReactNode } from "react";
import { planCoverage, type LaneAxis } from "@/lib/twin/coverage";
import {
  buildOccupancy,
  CELL_FREE,
  findPath,
  smoothPath,
  snapToFree,
  toWorld,
  type VirtualObstacle,
} from "@/lib/twin/occupancy";
import { parsePly } from "@/lib/twin/ply";
import { colorize, computeBounds, normalizeScan, voxelDownsample, type ColorMode } from "@/lib/twin/processing";
import { DEFAULT_RANSAC, detectPlanes, PLANE_KIND_LABEL, type DetectedPlane } from "@/lib/twin/ransac";
import { bakePlaneTexture } from "@/lib/twin/texture";
import type { LoadedScan, PointCloud } from "@/lib/twin/types";
import { TwinViewer, type ClickTarget } from "./viewer";

const SAMPLE_URL = "/samples/office-scan.ply";
const ROBOT_SPEED = 0.8; // m/s
/** お掃除ロボットの走行速度（家庭用の一般的な値） */
const CLEAN_SPEED = 0.3; // m/s
const PLAYBACK_OPTIONS = [1, 5, 20];

type Step = 1 | 2 | 3 | 4;
const STEPS: { id: Step; title: string; short: string }[] = [
  { id: 1, title: "LiDAR スキャン", short: "計測" },
  { id: 2, title: "前処理（間引き）", short: "前処理" },
  { id: 3, title: "面の検出とテクスチャ", short: "モデル化" },
  { id: 4, title: "シミュレーション", short: "活用" },
];

const COLOR_MODES: { id: ColorMode; label: string; note: string }[] = [
  { id: "rgb", label: "カメラの色", note: "カメラ画像から点に色を付けたもの（RGB）" },
  { id: "intensity", label: "反射強度", note: "レーザーがどれだけ強く返ってきたか。黒いモニターは弱く、白い壁は強い" },
  { id: "height", label: "高さ", note: "床からの高さで色分け" },
  { id: "scan", label: "スキャン地点", note: "どの地点から測った点か。複数地点を合成して死角を埋める" },
];

const VOXEL_OPTIONS = [
  { value: 0, label: "なし（元データ）" },
  { value: 0.02, label: "2 cm" },
  { value: 0.05, label: "5 cm（おすすめ）" },
  { value: 0.1, label: "10 cm" },
  { value: 0.2, label: "20 cm" },
];

type Detection = { source: PointCloud; planes: DetectedPlane[]; labels: Int16Array; ms: number };
type PlaneImage = { url: string; name: string; tile: number | null };
type ClickMode = "start" | "goal" | "obstacle";
type SimMode = "route" | "coverage";

const formatDuration = (sec: number) => {
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return m ? `${m} 分 ${s} 秒` : `${s} 秒`;
};

export default function DigitalTwinApp() {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<TwinViewer | null>(null);

  const [source, setSource] = useState<LoadedScan | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [zUp, setZUp] = useState(false);
  const [step, setStep] = useState<Step>(1);
  const [colorMode, setColorMode] = useState<ColorMode>("rgb");
  const [pointSize, setPointSize] = useState(0.025);
  const [scanPlaying, setScanPlaying] = useState(false);
  const [voxel, setVoxel] = useState(0.05);
  const [detection, setDetection] = useState<Detection | null>(null);
  const [detecting, setDetecting] = useState(false);
  const [showPoints, setShowPoints] = useState(false);
  const [planeColorView, setPlaneColorView] = useState(false);
  const [selectedPlane, setSelectedPlane] = useState<number | null>(null);
  const [planeImages, setPlaneImages] = useState<Record<number, PlaneImage>>({});
  const [simMode, setSimMode] = useState<SimMode>("route");
  const [laneAxis, setLaneAxis] = useState<LaneAxis>("x");
  const [playback, setPlayback] = useState(5);
  const [clickMode, setClickMode] = useState<ClickMode>("start");
  const [start, setStart] = useState<[number, number] | null>(null);
  const [goal, setGoal] = useState<[number, number] | null>(null);
  const [obstacles, setObstacles] = useState<VirtualObstacle[]>([]);
  const [robotRadius, setRobotRadius] = useState(0.25);
  const [showGrid, setShowGrid] = useState(true);
  const [hideCeiling, setHideCeiling] = useState(true);

  // ---------- 派生データ（入力が変わったときだけ計算し直す） ----------
  const scan = useMemo(() => (source ? normalizeScan(source, zUp) : null), [source, zUp]);
  const bounds = useMemo(() => (scan ? computeBounds(scan.cloud) : null), [scan]);
  const working = useMemo(() => (scan ? voxelDownsample(scan.cloud, voxel) : null), [scan, voxel]);
  // 前処理の設定を変えたら、古い検出結果は使わない
  const current = detection && detection.source === working ? detection : null;
  const planes = useMemo(() => current?.planes ?? [], [current]);
  const effectiveColorMode: ColorMode = step === 3 && planeColorView && current ? "plane" : colorMode;
  const colors = useMemo(
    () => (working ? colorize(working, effectiveColorMode, current?.labels ?? null) : null),
    [working, effectiveColorMode, current],
  );
  const grid = useMemo(
    () =>
      step === 4 && working
        ? buildOccupancy(working, { cell: 0.1, minY: 0.12, maxY: 1.8, robotRadius, obstacles })
        : null,
    [step, working, robotRadius, obstacles],
  );
  const route = useMemo(() => {
    if (simMode !== "route" || !grid || !start || !goal) return null;
    const s = snapToFree(grid, start[0], start[1]);
    const g = snapToFree(grid, goal[0], goal[1]);
    if (!s || !g) return { path: null, length: 0 };
    const cells = findPath(grid, s, g);
    if (!cells) return { path: null, length: 0 };
    const path = smoothPath(grid, cells).map(([cx, cz]) => toWorld(grid, cx, cz));
    let length = 0;
    for (let i = 1; i < path.length; i++) length += Math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]);
    return { path, length };
  }, [simMode, grid, start, goal]);
  const coverage = useMemo(() => {
    if (simMode !== "coverage" || !grid) return null;
    const dock = start ? snapToFree(grid, start[0], start[1]) : null;
    return planCoverage(grid, dock, robotRadius, laneAxis);
  }, [simMode, grid, start, robotRadius, laneAxis]);
  const freeArea = useMemo(() => {
    if (!grid) return 0;
    let n = 0;
    for (const c of grid.cells) if (c === CELL_FREE) n++;
    return n * grid.cell * grid.cell;
  }, [grid]);

  // ---------- データ読み込み ----------
  const loadScan = (scanData: LoadedScan) => {
    setSource(scanData);
    setLoadError(null);
    setDetection(null);
    setPlaneImages({});
    setSelectedPlane(null);
    setStart(null);
    setGoal(null);
    setObstacles([]);
    setStep(1);
    setColorMode(scanData.cloud.colors ? "rgb" : scanData.cloud.intensity ? "intensity" : "height");
  };

  useEffect(() => {
    let cancelled = false;
    fetch(SAMPLE_URL)
      .then((r) => {
        if (!r.ok) throw new Error(`サンプルを取得できませんでした（HTTP ${r.status}）。npm run generate:sample を実行してください`);
        return r.arrayBuffer();
      })
      .then((buf) => {
        if (cancelled) return;
        const { cloud, stations } = parsePly(buf);
        loadScan({ name: "サンプル: オフィス（合成データ）", cloud, stations });
      })
      .catch((e: Error) => !cancelled && setLoadError(e.message));
    return () => {
      cancelled = true;
    };
  }, []);

  const handleFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const { cloud, stations } = parsePly(await file.arrayBuffer());
      loadScan({ name: file.name, cloud, stations });
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : String(err));
    }
  };

  // ---------- three.js ビューアとの同期 ----------
  // three.js 側のクリックから、常に最新の state を見るハンドラを呼ぶための入れ物
  const handlers = useRef<{ plane: (id: number | null) => void; floor: (x: number, z: number) => void }>({
    plane: () => {},
    floor: () => {},
  });
  useEffect(() => {
    handlers.current = {
      plane: (id) => setSelectedPlane(id),
      floor: (x, z) => {
        if (clickMode === "start") {
          setStart([x, z]);
          if (simMode === "route") setClickMode("goal");
        } else if (clickMode === "goal") setGoal([x, z]);
        else setObstacles((prev) => [...prev, { id: Date.now(), x, z, w: 0.8, d: 0.8, h: 1.0 }]);
      },
    };
  });

  useEffect(() => {
    const viewer = new TwinViewer(containerRef.current!);
    viewer.onPlaneClick = (id) => handlers.current.plane(id);
    viewer.onFloorClick = (x, z) => handlers.current.floor(x, z);
    viewerRef.current = viewer;
    return () => {
      viewer.dispose();
      viewerRef.current = null;
    };
  }, []);

  useEffect(() => {
    viewerRef.current?.setCloud(working, colors);
  }, [working, colors]);

  useEffect(() => {
    if (bounds) viewerRef.current?.frame(bounds.min, bounds.max);
  }, [bounds]);

  useEffect(() => {
    // 天井付近（上端から 25cm）より上を切り取る
    viewerRef.current?.setCeilingCut(hideCeiling && bounds ? bounds.max[1] - 0.25 : null);
  }, [hideCeiling, bounds]);

  useEffect(() => {
    viewerRef.current?.setStations(scan?.stations ?? [], step === 1);
  }, [scan, step]);

  useEffect(() => {
    const visible = step <= 2 || showPoints || (step === 3 && planes.length === 0);
    viewerRef.current?.setPointStyle(pointSize, visible, step >= 3 && planes.length > 0 ? 0.35 : 1);
  }, [pointSize, step, showPoints, planes.length]);

  useEffect(() => {
    if (!scan) return;
    const baked = new Map<number, HTMLCanvasElement>();
    for (const p of planes) baked.set(p.id, bakePlaneTexture(scan.cloud, p, DEFAULT_RANSAC.threshold + 0.01));
    viewerRef.current?.setPlanes(planes, baked);
  }, [scan, planes]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    for (const p of planes) {
      const img = planeImages[p.id];
      viewer.setPlaneImage(p.id, img?.url ?? null, img?.tile ?? null);
    }
  }, [planes, planeImages]);

  useEffect(() => {
    viewerRef.current?.setPlaneStyle(step >= 3, step === 3 ? selectedPlane : null);
  }, [step, selectedPlane, planes]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    const target: ClickTarget = step === 3 ? "plane" : step === 4 ? "floor" : "none";
    viewer.clickTarget = target;
  }, [step]);

  useEffect(() => {
    viewerRef.current?.setGrid(grid);
  }, [grid]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    viewer.setGridVisible(showGrid);
    viewer.setObstacles(obstacles);
    viewer.setRobotRadius(robotRadius);
    if (simMode === "coverage") {
      viewer.setMarkers(start, null);
      viewer.setPath(coverage?.path ?? null, CLEAN_SPEED * playback, coverage);
    } else {
      viewer.setMarkers(start, goal);
      viewer.setPath(route?.path ?? null, ROBOT_SPEED);
    }
    viewer.setSimVisible(step === 4);
  }, [grid, showGrid, start, goal, obstacles, route, coverage, simMode, playback, robotRadius, step]);

  // ---------- 操作 ----------
  const playScan = () => {
    const viewer = viewerRef.current;
    if (!viewer) return;
    if (scanPlaying) {
      viewer.stopScan();
      return;
    }
    setScanPlaying(true);
    viewer.playScan(9000, () => setScanPlaying(false));
  };

  const runDetection = () => {
    if (!working) return;
    setDetecting(true);
    // 画面に「計算中」を表示してから重い計算を始める
    setTimeout(() => {
      const t0 = performance.now();
      const result = detectPlanes(working, DEFAULT_RANSAC);
      setDetection({ source: working, ...result, ms: performance.now() - t0 });
      setPlaneImages({});
      setSelectedPlane(null);
      setDetecting(false);
    }, 30);
  };

  const setImage = (id: number, img: PlaneImage | null) =>
    setPlaneImages((prev) => {
      const next = { ...prev };
      if (img) next[id] = img;
      else delete next[id];
      return next;
    });

  const handleImage = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file || selectedPlane === null) return;
    setImage(selectedPlane, { url: URL.createObjectURL(file), name: file.name, tile: null });
  };

  const goStep = (s: Step) => {
    viewerRef.current?.stopScan();
    setStep(s);
  };

  const rawCount = scan?.cloud.count ?? 0;
  const workCount = working?.count ?? 0;
  const selected = planes.find((p) => p.id === selectedPlane) ?? null;

  return (
    <div className="flex h-dvh flex-col bg-[#0b0f17] text-slate-200 lg:flex-row">
      <aside className="flex w-full shrink-0 flex-col border-slate-800 lg:h-full lg:w-[400px] lg:border-r">
        <header className="border-b border-slate-800 px-5 py-4">
          <h1 className="text-lg font-semibold text-white">デジタルツイン 体験デモ</h1>
          <p className="mt-1 text-xs leading-relaxed text-slate-400">
            現実の空間を LiDAR で測って点群にし、面と画像で 3D モデルを作り、その上でシミュレーションする流れを、順に試せます。
          </p>
        </header>

        <nav className="grid grid-cols-4 gap-1 border-b border-slate-800 p-2">
          {STEPS.map((s) => (
            <button
              key={s.id}
              type="button"
              onClick={() => goStep(s.id)}
              disabled={!scan}
              className={`rounded-md px-2 py-2 text-left text-xs transition-colors disabled:opacity-40 ${
                step === s.id ? "bg-sky-600 text-white" : "bg-slate-900 text-slate-300 hover:bg-slate-800"
              }`}
            >
              <span className="block text-[10px] opacity-70">STEP {s.id}</span>
              {s.short}
            </button>
          ))}
        </nav>

        <div className="flex-1 space-y-5 overflow-y-auto px-5 py-4 text-sm">
          {loadError && <p className="rounded-md bg-red-950 p-3 text-red-200">{loadError}</p>}
          {!scan && !loadError && <p className="text-slate-400">サンプル点群を読み込んでいます…</p>}

          {scan && step === 1 && (
            <>
              <Section title="LiDAR はどうやって空間を測るか">
                <p>
                  LiDAR はレーザー光を出し、物に当たって<strong>戻ってくるまでの時間</strong>から距離を測ります（ToF
                  方式）。スキャナが回転しながら角度ごとに測るので、「距離・水平角・仰角」の組がたくさん得られます。これを
                  xyz 座標に直したものが<strong>点群</strong>です。
                </p>
                <p>
                  1 か所から測ると物の裏側が影（死角）になるため、複数の地点で測って合成します（レジストレーション）。窓ガラスはレーザーが透過して戻らないので、点が欠けます。
                </p>
              </Section>
              <button type="button" onClick={playScan} className="btn-primary w-full">
                {scanPlaying ? "■ スキャン再生を止める" : "▶ スキャンを再生（測定順に表示）"}
              </button>
              <Section title="点の色分け">
                <div className="grid grid-cols-2 gap-2">
                  {COLOR_MODES.map((m) => (
                    <button
                      key={m.id}
                      type="button"
                      onClick={() => setColorMode(m.id)}
                      className={`rounded-md border px-2 py-1.5 text-xs ${
                        colorMode === m.id ? "border-sky-500 bg-sky-950 text-white" : "border-slate-700 hover:bg-slate-800"
                      }`}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
                <p className="text-xs text-slate-400">{COLOR_MODES.find((m) => m.id === colorMode)?.note}</p>
              </Section>
              <Range label="点の大きさ" value={pointSize} min={0.005} max={0.06} step={0.005} unit="m" onChange={setPointSize} />
              <Section title="データ">
                <Stat label="ファイル" value={scan.name} />
                <Stat label="点の数" value={`${rawCount.toLocaleString()} 点`} />
                <Stat label="スキャン地点" value={scan.stations.length ? `${scan.stations.length} か所（黄色の印）` : "記録なし"} />
                <label className="mt-2 block">
                  <span className="text-xs text-slate-400">自分の PLY ファイルを読み込む（iPhone の LiDAR アプリなどから書き出したもの）</span>
                  <input type="file" accept=".ply" onChange={handleFile} className="file-input mt-1" />
                </label>
                <label className="flex items-center gap-2 text-xs">
                  <input type="checkbox" checked={zUp} onChange={(e) => setZUp(e.target.checked)} />
                  Z 軸が上のデータとして扱う（倒れて表示されるときに）
                </label>
              </Section>
            </>
          )}

          {scan && step === 2 && (
            <>
              <Section title="なぜ間引くのか">
                <p>
                  スキャナの近くは点が密集し、遠くはまばらになります。点が多すぎると計算が重くなるので、空間を小さな立方体（<strong>ボクセル</strong>
                  ）に区切り、同じ立方体に入った点を平均して 1 点にまとめます。密度がそろい、ノイズも少し減ります。
                </p>
              </Section>
              <Section title="ボクセルの大きさ">
                <select
                  value={voxel}
                  onChange={(e) => setVoxel(Number(e.target.value))}
                  className="w-full rounded-md border border-slate-700 bg-slate-900 px-2 py-1.5"
                >
                  {VOXEL_OPTIONS.map((o) => (
                    <option key={o.value} value={o.value}>
                      {o.label}
                    </option>
                  ))}
                </select>
                <Stat label="元の点数" value={`${rawCount.toLocaleString()} 点`} />
                <Stat label="間引き後" value={`${workCount.toLocaleString()} 点（${((workCount / Math.max(rawCount, 1)) * 100).toFixed(1)}%）`} />
                <p className="text-xs text-slate-400">次のステップの面の検出とシミュレーションは、間引き後の点を使います。</p>
              </Section>
              <Range label="点の大きさ" value={pointSize} min={0.005} max={0.06} step={0.005} unit="m" onChange={setPointSize} />
            </>
          )}

          {scan && step === 3 && (
            <>
              <Section title="点の集まりから「面」を見つける">
                <p>
                  点群のままでは、どこが床でどこが壁かがわかりません。<strong>RANSAC</strong>
                  という手法で、ランダムに 3 点選んで平面を仮定し、その平面に乗る点を数える、を何百回も繰り返して、点が最も多く乗る平面を探します。見つけた点を除いて、残りから次の平面を探します。
                </p>
                <p>
                  見つけた面には、近くの点の色を画像として焼き付けます（<strong>テクスチャベイク</strong>
                  ）。好きな画像を貼ることもできます。こうして、軽くて見た目のよい 3D モデルになります。
                </p>
              </Section>
              <button type="button" onClick={runDetection} disabled={detecting} className="btn-primary w-full">
                {detecting ? "計算中…" : current ? "もう一度検出する" : "▶ 面を検出してモデルを作る"}
              </button>
              {current && (
                <>
                  <p className="text-xs text-slate-400">
                    {planes.length} 枚の面を検出（{workCount.toLocaleString()} 点、{Math.round(current.ms)} ms）。面に乗らなかった点は灰色です。
                  </p>
                  <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs">
                    <label className="flex items-center gap-2">
                      <input type="checkbox" checked={showPoints} onChange={(e) => setShowPoints(e.target.checked)} />
                      点群も重ねて表示
                    </label>
                    <label className="flex items-center gap-2">
                      <input type="checkbox" checked={planeColorView} onChange={(e) => setPlaneColorView(e.target.checked)} />
                      点を面ごとに色分け
                    </label>
                  </div>
                  <Section title="検出した面（クリックで選択。3D 上の面をクリックしても選べます）">
                    <ul className="max-h-56 space-y-1 overflow-y-auto">
                      {planes.map((p) => (
                        <li key={p.id}>
                          <button
                            type="button"
                            onClick={() => setSelectedPlane(p.id)}
                            className={`flex w-full justify-between rounded px-2 py-1 text-left text-xs ${
                              selectedPlane === p.id ? "bg-amber-900/60 text-white" : "hover:bg-slate-800"
                            }`}
                          >
                            <span>
                              #{p.id + 1} {PLANE_KIND_LABEL[p.kind]}
                              {planeImages[p.id] ? " 🖼" : ""}
                            </span>
                            <span className="text-slate-400">
                              {p.width.toFixed(1)}×{p.height.toFixed(1)} m / {p.pointCount.toLocaleString()} 点
                            </span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  </Section>
                  {selected && (
                    <Section title={`選択中: #${selected.id + 1} ${PLANE_KIND_LABEL[selected.kind]}`}>
                      <p className="text-xs text-slate-400">
                        高さ {selected.center[1].toFixed(2)} m、法線 ({selected.normal.map((v) => v.toFixed(2)).join(", ")})
                      </p>
                      <div className="grid grid-cols-2 gap-2">
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => setImage(selected.id, { url: "/samples/poster.png", name: "poster.png", tile: null })}
                        >
                          ポスター画像を貼る
                        </button>
                        <button
                          type="button"
                          className="btn-secondary"
                          onClick={() => setImage(selected.id, { url: "/samples/carpet.png", name: "carpet.png", tile: 1 })}
                        >
                          カーペット柄を敷く
                        </button>
                      </div>
                      <label className="block">
                        <span className="text-xs text-slate-400">手元の画像（写真など）を貼る</span>
                        <input type="file" accept="image/*" onChange={handleImage} className="file-input mt-1" />
                      </label>
                      {planeImages[selected.id] && (
                        <button type="button" className="btn-secondary w-full" onClick={() => setImage(selected.id, null)}>
                          点群から焼いたテクスチャに戻す
                        </button>
                      )}
                    </Section>
                  )}
                </>
              )}
            </>
          )}

          {scan && step === 4 && (
            <>
              <div className="grid grid-cols-2 gap-2">
                {(
                  [
                    ["route", "経路探索（A*）"],
                    ["coverage", "お掃除（網羅走行）"],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    onClick={() => {
                      setSimMode(id);
                      if (id === "coverage" && clickMode === "goal") setClickMode("start");
                    }}
                    className={`rounded-md px-2 py-2 text-xs ${
                      simMode === id ? "bg-sky-600 text-white" : "bg-slate-900 text-slate-300 hover:bg-slate-800"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
              <Section title="デジタルツインで「試す」">
                {simMode === "route" ? (
                  <p>
                    点群から床の<strong>占有グリッド</strong>（通れるマス／障害物のマス）を作り、搬送ロボットなどが 2 点間を移動する経路を
                    <strong>A*（エースター）探索</strong>で計算します。仮想の障害物を置けば、「ここに棚を置いたらロボットは通れるか」を、現場を動かさずに確かめられます。
                  </p>
                ) : (
                  <p>
                    お掃除ロボットのように、床のすみずみを塗りつぶすように走る経路を作ります（<strong>網羅走行</strong>
                    ）。ロボットの幅ごとのレーンを行ったり来たりし（<strong>ブストロフェドン</strong>
                    ）、行き止まりでは、まだ掃除していないいちばん近い場所へ移動します。走り終わると、壁際や家具の脚まわりなど、届かなかった場所が<strong>ピンク</strong>で表示されます。
                  </p>
                )}
              </Section>
              <Section title="クリックしたときの動作">
                <div className={`grid gap-2 ${simMode === "route" ? "grid-cols-3" : "grid-cols-2"}`}>
                  {(simMode === "route"
                    ? ([
                        ["start", "スタート"],
                        ["goal", "ゴール"],
                        ["obstacle", "障害物を置く"],
                      ] as const)
                    : ([
                        ["start", "充電ドック"],
                        ["obstacle", "障害物を置く"],
                      ] as const)
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setClickMode(id)}
                      className={`rounded-md border px-2 py-1.5 text-xs ${
                        clickMode === id ? "border-sky-500 bg-sky-950 text-white" : "border-slate-700 hover:bg-slate-800"
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <p className="text-xs text-slate-400">3D 表示の床をクリックしてください（ドラッグすると視点が回ります）。</p>
              </Section>
              <Range label="ロボットの半径" value={robotRadius} min={0.1} max={0.6} step={0.05} unit="m" onChange={setRobotRadius} />
              {simMode === "coverage" && (
                <>
                  <Section title="往復する向き">
                    <div className="grid grid-cols-2 gap-2">
                      {(
                        [
                          ["x", "横方向に往復"],
                          ["z", "縦方向に往復"],
                        ] as const
                      ).map(([id, label]) => (
                        <button
                          key={id}
                          type="button"
                          onClick={() => setLaneAxis(id)}
                          className={`rounded-md border px-2 py-1.5 text-xs ${
                            laneAxis === id ? "border-sky-500 bg-sky-950 text-white" : "border-slate-700 hover:bg-slate-800"
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                    <p className="text-xs text-slate-400">部屋の形や家具の置き方によって、どちらが短く済むかが変わります。</p>
                  </Section>
                  <Section title="再生速度">
                    <div className="grid grid-cols-3 gap-2">
                      {PLAYBACK_OPTIONS.map((v) => (
                        <button
                          key={v}
                          type="button"
                          onClick={() => setPlayback(v)}
                          className={`rounded-md border px-2 py-1.5 text-xs ${
                            playback === v ? "border-sky-500 bg-sky-950 text-white" : "border-slate-700 hover:bg-slate-800"
                          }`}
                        >
                          ×{v}
                        </button>
                      ))}
                    </div>
                  </Section>
                </>
              )}
              <Section title="結果">
                <Stat label="通れる床の面積" value={`${freeArea.toFixed(1)} m²`} />
                {simMode === "coverage" ? (
                  coverage ? (
                    <>
                      <Stat
                        label="掃除できた面積"
                        value={`${coverage.coveredArea.toFixed(1)} / ${coverage.floorArea.toFixed(1)} m²（${(
                          (coverage.coveredArea / Math.max(coverage.floorArea, 1e-9)) *
                          100
                        ).toFixed(1)}%）`}
                      />
                      <Stat label="取り残し" value={`${(coverage.floorArea - coverage.coveredArea).toFixed(1)} m²`} />
                      <Stat label="走行距離" value={`${coverage.length.toFixed(1)} m`} />
                      <Stat label="所要時間" value={`約 ${formatDuration(coverage.length / CLEAN_SPEED)}（${CLEAN_SPEED} m/s）`} />
                    </>
                  ) : (
                    <Stat label="掃除" value="通れる床がありません" />
                  )
                ) : (
                  <Stat
                    label="経路"
                    value={
                      !start || !goal
                        ? "スタートとゴールを指定してください"
                        : route?.path
                          ? `${route.length.toFixed(2)} m（約 ${(route.length / ROBOT_SPEED).toFixed(1)} 秒）`
                          : "通れる経路がありません"
                    }
                  />
                )}
                <Stat label="仮想の障害物" value={`${obstacles.length} 個`} />
                <div className="grid grid-cols-2 gap-2 pt-1">
                  <button type="button" className="btn-secondary" onClick={() => setObstacles([])} disabled={!obstacles.length}>
                    障害物を全て消す
                  </button>
                  <button
                    type="button"
                    className="btn-secondary"
                    onClick={() => {
                      setStart(null);
                      setGoal(null);
                      setClickMode("start");
                    }}
                  >
                    {simMode === "coverage" ? "ドックをリセット" : "経路をリセット"}
                  </button>
                </div>
                <label className="flex items-center gap-2 text-xs">
                  <input type="checkbox" checked={showGrid} onChange={(e) => setShowGrid(e.target.checked)} />
                  占有グリッドを表示
                </label>
                <label className="flex items-center gap-2 text-xs">
                  <input type="checkbox" checked={showPoints} onChange={(e) => setShowPoints(e.target.checked)} />
                  点群を重ねて表示
                </label>
              </Section>
              {planes.length === 0 && (
                <p className="text-xs text-amber-300">STEP 3 で面を検出すると、点群の代わりに 3D モデルの上でシミュレーションできます。</p>
              )}
            </>
          )}
        </div>
      </aside>

      <main className="relative min-h-[50vh] flex-1">
        <div ref={containerRef} className="absolute inset-0" />
        <div className="pointer-events-none absolute bottom-3 left-3 rounded-md bg-black/60 px-3 py-2 text-xs text-slate-300">
          <p>左ドラッグ: 回転 / 右ドラッグ: 移動 / ホイール: ズーム</p>
          {step === 4 && (
            <p className="mt-1 flex gap-3">
              <Legend color="bg-emerald-400/60" label="通れる" />
              <Legend color="bg-red-500" label="障害物" />
              <Legend color="bg-orange-400/70" label="ぶつかる範囲" />
              <Legend color="bg-slate-500" label="未計測" />
              {simMode === "coverage" && (
                <>
                  <Legend color="bg-blue-500/70" label="掃除済み" />
                  <Legend color="bg-pink-500" label="取り残し" />
                </>
              )}
            </p>
          )}
        </div>
        <div className="absolute right-3 top-3 flex items-center gap-3 rounded-md bg-black/60 px-3 py-1.5 text-xs text-slate-300">
          <span>
            STEP {step}: {STEPS[step - 1].title}
          </span>
          <label className="flex items-center gap-1.5">
            <input type="checkbox" checked={hideCeiling} onChange={(e) => setHideCeiling(e.target.checked)} />
            天井を隠す
          </label>
        </div>
      </main>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-2">
      <h2 className="text-xs font-semibold uppercase tracking-wide text-sky-300">{title}</h2>
      <div className="space-y-2 leading-relaxed text-slate-300">{children}</div>
    </section>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex justify-between gap-3 text-xs">
      <span className="shrink-0 text-slate-400">{label}</span>
      <span className="text-right text-slate-100">{value}</span>
    </div>
  );
}

function Range(props: { label: string; value: number; min: number; max: number; step: number; unit: string; onChange: (v: number) => void }) {
  return (
    <label className="block space-y-1">
      <span className="flex justify-between text-xs text-slate-400">
        {props.label}
        <span className="text-slate-200">
          {props.value.toFixed(3).replace(/0+$/, "").replace(/\.$/, "")} {props.unit}
        </span>
      </span>
      <input
        type="range"
        className="w-full accent-sky-500"
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        onChange={(e) => props.onChange(Number(e.target.value))}
      />
    </label>
  );
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <span className="flex items-center gap-1">
      <span className={`inline-block h-2.5 w-2.5 rounded-sm ${color}`} />
      {label}
    </span>
  );
}
