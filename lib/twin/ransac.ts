import type { PointCloud, Vec3 } from "./types";

// RANSAC（RANdom SAmple Consensus）で点群から平面を見つける。
//   1. ランダムに 3 点選び、その 3 点を通る平面を仮に作る
//   2. 平面からの距離が閾値以内の点（インライア）を数える
//   3. これを何百回も繰り返し、いちばん多くの点が乗った平面を採用する
//   4. 採用した点を取り除いて、残りの点で次の平面を探す
// ノイズや外れ値が混じっていても、多数派の「面」を安定して見つけられる。

export type PlaneKind = "floor" | "ceiling" | "wall" | "horizontal" | "other";

export const PLANE_KIND_LABEL: Record<PlaneKind, string> = {
  floor: "床",
  ceiling: "天井",
  wall: "壁・垂直面",
  horizontal: "水平面（机など）",
  other: "斜めの面",
};

export type DetectedPlane = {
  id: number;
  kind: PlaneKind;
  /** 平面の式 n·p + d = 0 */
  normal: Vec3;
  d: number;
  /** 平面内の座標軸（u: 横, v: 縦）と、点が乗っている範囲 */
  u: Vec3;
  v: Vec3;
  sMin: number;
  sMax: number;
  tMin: number;
  tMax: number;
  center: Vec3;
  width: number;
  height: number;
  pointCount: number;
};

export type RansacOptions = {
  maxPlanes: number;
  /** 平面からこの距離（m）以内の点を「乗っている」とみなす */
  threshold: number;
  iterations: number;
  /** これより点が少ない平面は採用しない */
  minPoints: number;
  /** 同じ平面上でも離れた塊を分けるための格子サイズ（m） */
  cellSize: number;
};

export const DEFAULT_RANSAC: RansacOptions = {
  maxPlanes: 14,
  threshold: 0.03,
  iterations: 400,
  minPoints: 250,
  cellSize: 0.12,
};

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (a: Vec3): Vec3 => {
  const l = Math.hypot(a[0], a[1], a[2]);
  return [a[0] / l, a[1] / l, a[2] / l];
};

/** 3x3 対称行列の最小固有値に対応する固有ベクトル（ヤコビ法）= 点の広がりが最も小さい方向 = 法線 */
function smallestEigenvector(m: number[][]): Vec3 {
  const a = m.map((r) => [...r]);
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let sweep = 0; sweep < 30; sweep++) {
    for (const [p, q] of [
      [0, 1],
      [0, 2],
      [1, 2],
    ]) {
      if (Math.abs(a[p][q]) < 1e-12) continue;
      const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
      const c = 1 / Math.sqrt(t * t + 1);
      const s = t * c;
      for (let k = 0; k < 3; k++) {
        const akp = a[k][p];
        const akq = a[k][q];
        a[k][p] = c * akp - s * akq;
        a[k][q] = s * akp + c * akq;
      }
      for (let k = 0; k < 3; k++) {
        const apk = a[p][k];
        const aqk = a[q][k];
        a[p][k] = c * apk - s * aqk;
        a[q][k] = s * apk + c * aqk;
      }
      for (let k = 0; k < 3; k++) {
        const vkp = v[k][p];
        const vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq;
        v[k][q] = s * vkp + c * vkq;
      }
    }
  }
  let best = 0;
  for (let i = 1; i < 3; i++) if (a[i][i] < a[best][best]) best = i;
  return normalize([v[0][best], v[1][best], v[2][best]]);
}

/** インライア全体に最小二乗で平面を当てはめ直す（3 点だけで作った平面より正確になる） */
function refitPlane(pos: Float32Array, idx: ArrayLike<number>): { normal: Vec3; d: number } {
  const c: Vec3 = [0, 0, 0];
  for (let k = 0; k < idx.length; k++) for (let a = 0; a < 3; a++) c[a] += pos[idx[k] * 3 + a];
  for (let a = 0; a < 3; a++) c[a] /= idx.length;
  const m = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let k = 0; k < idx.length; k++) {
    const d0 = pos[idx[k] * 3] - c[0];
    const d1 = pos[idx[k] * 3 + 1] - c[1];
    const d2 = pos[idx[k] * 3 + 2] - c[2];
    m[0][0] += d0 * d0;
    m[0][1] += d0 * d1;
    m[0][2] += d0 * d2;
    m[1][1] += d1 * d1;
    m[1][2] += d1 * d2;
    m[2][2] += d2 * d2;
  }
  m[1][0] = m[0][1];
  m[2][0] = m[0][2];
  m[2][1] = m[1][2];
  const normal = smallestEigenvector(m);
  return { normal, d: -dot(normal, c) };
}

function planeAxes(normal: Vec3): { u: Vec3; v: Vec3 } {
  // 水平面は u = X 方向、垂直面は v = 上方向になるように軸を取る
  const horizontal = Math.abs(normal[1]) > 0.9;
  const u = horizontal ? normalize(cross(normal, [0, 0, 1])) : normalize(cross([0, 1, 0], normal));
  return { u, v: cross(normal, u) };
}

/** 同じ平面上でも離れている塊（例: 同じ高さの別々の机）を分け、最大の塊だけ返す */
function largestComponent(pos: Float32Array, idx: number[], u: Vec3, v: Vec3, cell: number): number[] {
  const cells = new Map<string, number[]>();
  for (const i of idx) {
    const p: Vec3 = [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
    const key = `${Math.floor(dot(p, u) / cell)},${Math.floor(dot(p, v) / cell)}`;
    const list = cells.get(key);
    if (list) list.push(i);
    else cells.set(key, [i]);
  }
  const seen = new Set<string>();
  let best: number[] = [];
  for (const start of cells.keys()) {
    if (seen.has(start)) continue;
    const comp: number[] = [];
    const queue = [start];
    seen.add(start);
    while (queue.length) {
      const key = queue.pop()!;
      comp.push(...cells.get(key)!);
      const [cx, cy] = key.split(",").map(Number);
      for (let dx = -1; dx <= 1; dx++) {
        for (let dy = -1; dy <= 1; dy++) {
          const nk = `${cx + dx},${cy + dy}`;
          if (!seen.has(nk) && cells.has(nk)) {
            seen.add(nk);
            queue.push(nk);
          }
        }
      }
    }
    if (comp.length > best.length) best = comp;
  }
  return best;
}

function quantile(sorted: Float64Array, q: number) {
  return sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(q * sorted.length)))];
}

export function detectPlanes(
  cloud: PointCloud,
  opts: RansacOptions = DEFAULT_RANSAC,
  seed = 1,
): { planes: DetectedPlane[]; labels: Int16Array } {
  const pos = cloud.positions;
  const labels = new Int16Array(cloud.count).fill(-1);
  let remaining: number[] = Array.from({ length: cloud.count }, (_, i) => i);
  const planes: DetectedPlane[] = [];

  let s = seed >>> 0;
  const rand = () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const point = (i: number): Vec3 => [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
  let maxY = -Infinity;
  for (let i = 0; i < cloud.count; i++) maxY = Math.max(maxY, pos[i * 3 + 1]);

  let failures = 0;
  while (planes.length < opts.maxPlanes && remaining.length >= opts.minPoints && failures < 4) {
    // 評価は一部の点だけで行って高速化する
    const sampleSize = Math.min(remaining.length, 4000);
    const sample = Array.from({ length: sampleSize }, () => remaining[Math.floor(rand() * remaining.length)]);

    let bestScore = -1;
    let bestNormal: Vec3 = [0, 1, 0];
    let bestD = 0;
    for (let it = 0; it < opts.iterations; it++) {
      const a = point(remaining[Math.floor(rand() * remaining.length)]);
      const b = point(remaining[Math.floor(rand() * remaining.length)]);
      const c = point(remaining[Math.floor(rand() * remaining.length)]);
      const n = cross([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
      const len = Math.hypot(n[0], n[1], n[2]);
      if (len < 1e-6) continue;
      const normal: Vec3 = [n[0] / len, n[1] / len, n[2] / len];
      const d = -dot(normal, a);
      let score = 0;
      for (const i of sample) {
        if (Math.abs(normal[0] * pos[i * 3] + normal[1] * pos[i * 3 + 1] + normal[2] * pos[i * 3 + 2] + d) < opts.threshold) score++;
      }
      if (score > bestScore) {
        bestScore = score;
        bestNormal = normal;
        bestD = d;
      }
    }

    const inliersOf = (normal: Vec3, d: number) =>
      remaining.filter(
        (i) => Math.abs(normal[0] * pos[i * 3] + normal[1] * pos[i * 3 + 1] + normal[2] * pos[i * 3 + 2] + d) < opts.threshold,
      );
    let inliers = inliersOf(bestNormal, bestD);
    if (inliers.length >= 3) {
      const refit = refitPlane(pos, inliers);
      bestNormal = refit.normal;
      bestD = refit.d;
      inliers = inliersOf(bestNormal, bestD);
    }
    const { u, v } = planeAxes(bestNormal);
    const comp = inliers.length ? largestComponent(pos, inliers, u, v, opts.cellSize) : [];
    if (comp.length < opts.minPoints) {
      // 小さな面しか見つからなかった: その点は以降の探索から外す
      const drop = new Set(comp);
      remaining = remaining.filter((i) => !drop.has(i));
      failures++;
      continue;
    }
    failures = 0;

    const ss = new Float64Array(comp.length);
    const ts = new Float64Array(comp.length);
    comp.forEach((i, k) => {
      const p = point(i);
      ss[k] = dot(p, u);
      ts[k] = dot(p, v);
    });
    ss.sort();
    ts.sort();
    const sMin = quantile(ss, 0.003);
    const sMax = quantile(ss, 0.997);
    const tMin = quantile(ts, 0.003);
    const tMax = quantile(ts, 0.997);
    const sm = (sMin + sMax) / 2;
    const tm = (tMin + tMax) / 2;
    const center: Vec3 = [
      -bestD * bestNormal[0] + u[0] * sm + v[0] * tm,
      -bestD * bestNormal[1] + u[1] * sm + v[1] * tm,
      -bestD * bestNormal[2] + u[2] * sm + v[2] * tm,
    ];
    const ny = Math.abs(bestNormal[1]);
    let kind: PlaneKind = "other";
    if (ny > 0.9) kind = center[1] < 0.15 ? "floor" : center[1] > maxY - 0.3 ? "ceiling" : "horizontal";
    else if (ny < 0.2) kind = "wall";

    const id = planes.length;
    for (const i of comp) labels[i] = id;
    const used = new Set(comp);
    remaining = remaining.filter((i) => !used.has(i));
    planes.push({
      id,
      kind,
      normal: bestNormal,
      d: bestD,
      u,
      v,
      sMin,
      sMax,
      tMin,
      tMax,
      center,
      width: sMax - sMin,
      height: tMax - tMin,
      pointCount: comp.length,
    });
  }
  return { planes, labels };
}
