import type { LoadedScan, PointCloud, Station } from "./types";

export type Bounds = { min: [number, number, number]; max: [number, number, number] };

export function computeBounds(cloud: PointCloud): Bounds {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  const p = cloud.positions;
  for (let i = 0; i < cloud.count; i++) {
    for (let a = 0; a < 3; a++) {
      const v = p[i * 3 + a];
      if (v < min[a]) min[a] = v;
      if (v > max[a]) max[a] = v;
    }
  }
  return { min, max };
}

/** 外れ値に引きずられないよう、ランダムに抜き出した点から分位点を求める */
function percentiles(cloud: PointCloud, axis: number, qs: number[]): number[] {
  const n = Math.min(cloud.count, 20000);
  const sample = new Float32Array(n);
  const step = cloud.count / n;
  for (let i = 0; i < n; i++) sample[i] = cloud.positions[Math.floor(i * step) * 3 + axis];
  sample.sort();
  return qs.map((q) => sample[Math.min(n - 1, Math.floor(q * n))]);
}

/**
 * 読み込んだ点群を扱いやすい座標にそろえる。
 * - zUp: Z が上の機器（多くの LiDAR / CAD）の座標を、Y が上の three.js の座標に変換
 * - 床（下側 1% の高さ）を y = 0、水平方向の中心を原点に移動
 */
export function normalizeScan(scan: LoadedScan, zUp: boolean): LoadedScan {
  const src = scan.cloud;
  const positions = new Float32Array(src.positions);
  const convert = (x: number, y: number, z: number): [number, number, number] => (zUp ? [x, z, -y] : [x, y, z]);
  for (let i = 0; i < src.count; i++) {
    const [x, y, z] = convert(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
    positions[i * 3] = x;
    positions[i * 3 + 1] = y;
    positions[i * 3 + 2] = z;
  }
  const cloud: PointCloud = { ...src, positions };
  const [x0, x1] = percentiles(cloud, 0, [0.01, 0.99]);
  const [floor] = percentiles(cloud, 1, [0.01]);
  const [z0, z1] = percentiles(cloud, 2, [0.01, 0.99]);
  const offset = [-(x0 + x1) / 2, -floor, -(z0 + z1) / 2];
  for (let i = 0; i < cloud.count; i++) {
    for (let a = 0; a < 3; a++) positions[i * 3 + a] += offset[a];
  }
  const stations: Station[] = scan.stations.map((s) => {
    const [x, y, z] = convert(...s.position);
    return { id: s.id, position: [x + offset[0], y + offset[1], z + offset[2]] };
  });
  return { name: scan.name, cloud, stations };
}

/**
 * ボクセルダウンサンプリング: 空間を一辺 size の立方体（ボクセル）に区切り、
 * 同じボクセルに入った点を平均して 1 点にまとめる。点の密度が均一になり、後の計算が速くなる。
 */
export function voxelDownsample(cloud: PointCloud, size: number): PointCloud {
  if (size <= 0) return cloud;
  const map = new Map<number, number>();
  const sums: number[] = []; // x, y, z, r, g, b, intensity, count
  const scan: number[] = [];
  const p = cloud.positions;
  for (let i = 0; i < cloud.count; i++) {
    // 17bit ずつ詰めて 1 つの数値キーにする（各軸 ±65536 ボクセルまで、合計 51bit で精度内）
    const kx = Math.floor(p[i * 3] / size) + 65536;
    const ky = Math.floor(p[i * 3 + 1] / size) + 65536;
    const kz = Math.floor(p[i * 3 + 2] / size) + 65536;
    const key = (kx * 131072 + ky) * 131072 + kz;
    let v = map.get(key);
    if (v === undefined) {
      v = map.size;
      map.set(key, v);
      sums.push(0, 0, 0, 0, 0, 0, 0, 0);
      scan.push(cloud.scanId ? cloud.scanId[i] : 0);
    }
    const o = v * 8;
    sums[o] += p[i * 3];
    sums[o + 1] += p[i * 3 + 1];
    sums[o + 2] += p[i * 3 + 2];
    if (cloud.colors) {
      sums[o + 3] += cloud.colors[i * 3];
      sums[o + 4] += cloud.colors[i * 3 + 1];
      sums[o + 5] += cloud.colors[i * 3 + 2];
    }
    if (cloud.intensity) sums[o + 6] += cloud.intensity[i];
    sums[o + 7] += 1;
  }
  const n = map.size;
  const out: PointCloud = {
    count: n,
    positions: new Float32Array(n * 3),
    colors: cloud.colors ? new Uint8Array(n * 3) : null,
    intensity: cloud.intensity ? new Float32Array(n) : null,
    scanId: cloud.scanId ? Uint8Array.from(scan) : null,
  };
  for (let v = 0; v < n; v++) {
    const o = v * 8;
    const c = sums[o + 7];
    for (let a = 0; a < 3; a++) out.positions[v * 3 + a] = sums[o + a] / c;
    if (out.colors) for (let a = 0; a < 3; a++) out.colors[v * 3 + a] = sums[o + 3 + a] / c;
    if (out.intensity) out.intensity[v] = sums[o + 6] / c;
  }
  return out;
}

// ---------- 表示用の色付け ----------

export type ColorMode = "rgb" | "intensity" | "height" | "scan" | "plane";

/** 青→シアン→緑→黄→赤 のカラーマップ（t: 0-1） */
export function rainbow(t: number): [number, number, number] {
  const x = Math.max(0, Math.min(1, t));
  const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 3)));
  const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 2)));
  const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * x - 1)));
  return [r, g, b];
}

export const SCAN_COLORS: [number, number, number][] = [
  [0.95, 0.35, 0.3],
  [0.25, 0.7, 0.95],
  [0.45, 0.85, 0.35],
  [0.95, 0.75, 0.2],
  [0.75, 0.45, 0.95],
];

export function labelColor(label: number): [number, number, number] {
  if (label < 0) return [0.45, 0.45, 0.48];
  // 黄金角で色相を回して、隣り合う番号の色が似ないようにする
  const h = (label * 137.508) % 360;
  const s = 0.65;
  const l = 0.55;
  const k = (n: number) => (n + h / 30) % 12;
  const a = s * Math.min(l, 1 - l);
  const f = (n: number) => l - a * Math.max(-1, Math.min(k(n) - 3, 9 - k(n), 1));
  return [f(0), f(8), f(4)];
}

/** 表示モードに応じた頂点色（0-1 の float）を作る */
export function colorize(cloud: PointCloud, mode: ColorMode, labels: Int16Array | null): Float32Array {
  const out = new Float32Array(cloud.count * 3);
  const set = (i: number, c: [number, number, number]) => {
    out[i * 3] = c[0];
    out[i * 3 + 1] = c[1];
    out[i * 3 + 2] = c[2];
  };
  const effective =
    (mode === "rgb" && !cloud.colors) ||
    (mode === "intensity" && !cloud.intensity) ||
    (mode === "scan" && !cloud.scanId) ||
    (mode === "plane" && !labels)
      ? "height"
      : mode;
  let maxY = 0;
  if (effective === "height") for (let i = 0; i < cloud.count; i++) maxY = Math.max(maxY, cloud.positions[i * 3 + 1]);
  for (let i = 0; i < cloud.count; i++) {
    switch (effective) {
      case "rgb":
        set(i, [cloud.colors![i * 3] / 255, cloud.colors![i * 3 + 1] / 255, cloud.colors![i * 3 + 2] / 255]);
        break;
      case "intensity": {
        // 弱い反射も見えるよう、少し持ち上げてから色を付ける
        set(i, rainbow(Math.sqrt(cloud.intensity![i])));
        break;
      }
      case "scan":
        set(i, SCAN_COLORS[cloud.scanId![i] % SCAN_COLORS.length]);
        break;
      case "plane":
        set(i, labelColor(labels![i]));
        break;
      default:
        set(i, rainbow(cloud.positions[i * 3 + 1] / Math.max(maxY, 0.01)));
    }
  }
  return out;
}
