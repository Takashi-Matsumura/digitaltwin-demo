import type { PointCloud } from "./types";

// 占有グリッド（Occupancy Grid）: 床を細かいマス目に区切り、各マスが
// 「通れる」「障害物」「わからない（スキャンで見えていない）」のどれかを記録した地図。
// 自律移動ロボットや AGV が経路を考えるときに使う代表的な表現。

export const CELL_FREE = 0;
export const CELL_OBSTACLE = 1;
/** ロボットの半径ぶん障害物を膨らませた領域。中心がここに入るとぶつかる */
export const CELL_INFLATED = 2;
export const CELL_UNKNOWN = 3;

export type VirtualObstacle = { id: number; x: number; z: number; w: number; d: number; h: number };

export type OccupancyGrid = {
  cell: number;
  originX: number;
  originZ: number;
  nx: number;
  nz: number;
  cells: Uint8Array;
};

export type OccupancyOptions = {
  cell: number;
  /** この高さの範囲にある点を障害物とみなす（床と天井を除く） */
  minY: number;
  maxY: number;
  robotRadius: number;
  obstacles: VirtualObstacle[];
};

export function buildOccupancy(cloud: PointCloud, opts: OccupancyOptions): OccupancyGrid {
  const p = cloud.positions;
  let x0 = Infinity;
  let x1 = -Infinity;
  let z0 = Infinity;
  let z1 = -Infinity;
  for (let i = 0; i < cloud.count; i++) {
    x0 = Math.min(x0, p[i * 3]);
    x1 = Math.max(x1, p[i * 3]);
    z0 = Math.min(z0, p[i * 3 + 2]);
    z1 = Math.max(z1, p[i * 3 + 2]);
  }
  const { cell } = opts;
  const nx = Math.max(1, Math.ceil((x1 - x0) / cell));
  const nz = Math.max(1, Math.ceil((z1 - z0) / cell));
  const hits = new Uint16Array(nx * nz);
  const floorSeen = new Uint8Array(nx * nz);
  for (let i = 0; i < cloud.count; i++) {
    const cx = Math.min(nx - 1, Math.floor((p[i * 3] - x0) / cell));
    const cz = Math.min(nz - 1, Math.floor((p[i * 3 + 2] - z0) / cell));
    const y = p[i * 3 + 1];
    const k = cz * nx + cx;
    if (y < 0.08) floorSeen[k] = 1;
    else if (y >= opts.minY && y <= opts.maxY && hits[k] < 65535) hits[k]++;
  }
  const cells = new Uint8Array(nx * nz);
  for (let k = 0; k < cells.length; k++) {
    // ノイズの 1 点だけで障害物にしないよう、2 点以上で判定
    cells[k] = hits[k] >= 2 ? CELL_OBSTACLE : floorSeen[k] ? CELL_FREE : CELL_UNKNOWN;
  }
  // スキャナから遠い床は測定線の間隔が広がり、点の入らないマスが筋状に残る。
  // 周りの大半が「通れる」マスなら、測り漏れとみなして埋める
  for (let pass = 0; pass < 3; pass++) {
    const prev = new Uint8Array(cells);
    for (let cz = 1; cz < nz - 1; cz++) {
      for (let cx = 1; cx < nx - 1; cx++) {
        if (prev[cz * nx + cx] !== CELL_UNKNOWN) continue;
        let free = 0;
        for (let dz = -1; dz <= 1; dz++) {
          for (let dx = -1; dx <= 1; dx++) if (prev[(cz + dz) * nx + cx + dx] === CELL_FREE) free++;
        }
        if (free >= 5) cells[cz * nx + cx] = CELL_FREE;
      }
    }
  }
  // 仮想の障害物（What-if シミュレーション用）を書き込む
  for (const o of opts.obstacles) {
    const ax = Math.floor((o.x - o.w / 2 - x0) / cell);
    const bx = Math.floor((o.x + o.w / 2 - x0) / cell);
    const az = Math.floor((o.z - o.d / 2 - z0) / cell);
    const bz = Math.floor((o.z + o.d / 2 - z0) / cell);
    for (let cz = Math.max(0, az); cz <= Math.min(nz - 1, bz); cz++) {
      for (let cx = Math.max(0, ax); cx <= Math.min(nx - 1, bx); cx++) cells[cz * nx + cx] = CELL_OBSTACLE;
    }
  }
  // 障害物をロボットの半径ぶん膨らませる
  const r = Math.ceil(opts.robotRadius / cell);
  const inflated = new Uint8Array(cells);
  for (let cz = 0; cz < nz; cz++) {
    for (let cx = 0; cx < nx; cx++) {
      if (cells[cz * nx + cx] !== CELL_OBSTACLE) continue;
      for (let dz = -r; dz <= r; dz++) {
        for (let dx = -r; dx <= r; dx++) {
          if (dx * dx + dz * dz > r * r) continue;
          const x = cx + dx;
          const z = cz + dz;
          if (x < 0 || z < 0 || x >= nx || z >= nz) continue;
          if (inflated[z * nx + x] === CELL_FREE) inflated[z * nx + x] = CELL_INFLATED;
        }
      }
    }
  }
  return { cell, originX: x0, originZ: z0, nx, nz, cells: inflated };
}

export const toCell = (g: OccupancyGrid, x: number, z: number): [number, number] => [
  Math.floor((x - g.originX) / g.cell),
  Math.floor((z - g.originZ) / g.cell),
];
export const toWorld = (g: OccupancyGrid, cx: number, cz: number): [number, number] => [
  g.originX + (cx + 0.5) * g.cell,
  g.originZ + (cz + 0.5) * g.cell,
];
export const walkable = (g: OccupancyGrid, cx: number, cz: number) =>
  cx >= 0 && cz >= 0 && cx < g.nx && cz < g.nz && g.cells[cz * g.nx + cx] === CELL_FREE;

/** クリック位置が通れないマスなら、いちばん近い通れるマスに寄せる */
export function snapToFree(g: OccupancyGrid, x: number, z: number): [number, number] | null {
  const [cx, cz] = toCell(g, x, z);
  for (let r = 0; r < 15; r++) {
    let best: [number, number] | null = null;
    let bestD = Infinity;
    for (let dz = -r; dz <= r; dz++) {
      for (let dx = -r; dx <= r; dx++) {
        if (Math.max(Math.abs(dx), Math.abs(dz)) !== r) continue;
        if (walkable(g, cx + dx, cz + dz) && dx * dx + dz * dz < bestD) {
          bestD = dx * dx + dz * dz;
          best = [cx + dx, cz + dz];
        }
      }
    }
    if (best) return best;
  }
  return null;
}

/**
 * A*（エースター）探索: 「ここまでの距離 + ゴールまでの直線的な見込み距離」が
 * 小さいマスから順に調べることで、最短経路を効率よく見つける。
 */
export function findPath(g: OccupancyGrid, start: [number, number], goal: [number, number]): [number, number][] | null {
  const N = g.nx * g.nz;
  const gScore = new Float32Array(N).fill(Infinity);
  const came = new Int32Array(N).fill(-1);
  const closed = new Uint8Array(N);
  const s = start[1] * g.nx + start[0];
  const t = goal[1] * g.nx + goal[0];
  const h = (k: number) => {
    const dx = Math.abs((k % g.nx) - goal[0]);
    const dz = Math.abs(Math.floor(k / g.nx) - goal[1]);
    return Math.max(dx, dz) + (Math.SQRT2 - 1) * Math.min(dx, dz);
  };
  // 二分ヒープ（f 値の小さい順に取り出す）
  const heap: [number, number][] = [];
  const push = (f: number, k: number) => {
    heap.push([f, k]);
    let i = heap.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (heap[parent][0] <= heap[i][0]) break;
      [heap[parent], heap[i]] = [heap[i], heap[parent]];
      i = parent;
    }
  };
  const pop = () => {
    const top = heap[0];
    const last = heap.pop()!;
    if (heap.length) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1;
        const r = l + 1;
        let m = i;
        if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
        if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]];
        i = m;
      }
    }
    return top;
  };

  gScore[s] = 0;
  push(h(s), s);
  while (heap.length) {
    const [, k] = pop();
    if (closed[k]) continue;
    if (k === t) break;
    closed[k] = 1;
    const cx = k % g.nx;
    const cz = Math.floor(k / g.nx);
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dz) continue;
        const x = cx + dx;
        const z = cz + dz;
        if (!walkable(g, x, z)) continue;
        // 斜め移動で障害物の角をすり抜けない
        if (dx && dz && (!walkable(g, cx + dx, cz) || !walkable(g, cx, cz + dz))) continue;
        const nk = z * g.nx + x;
        const ng = gScore[k] + (dx && dz ? Math.SQRT2 : 1);
        if (ng < gScore[nk]) {
          gScore[nk] = ng;
          came[nk] = k;
          push(ng + h(nk), nk);
        }
      }
    }
  }
  if (s !== t && came[t] < 0) return null;
  const path: [number, number][] = [];
  for (let k = t; k >= 0; k = k === s ? -1 : came[k]) path.push([k % g.nx, Math.floor(k / g.nx)]);
  return path.reverse();
}

/** マスの中心どうしが、通れるマスだけを通って直線で結べるか */
export function lineOfSight(g: OccupancyGrid, a: [number, number], b: [number, number]) {
  const steps = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) * 3);
  for (let i = 0; i <= steps; i++) {
    const t = steps ? i / steps : 0;
    if (!walkable(g, Math.round(a[0] + (b[0] - a[0]) * t), Math.round(a[1] + (b[1] - a[1]) * t))) return false;
  }
  return true;
}

/** ジグザグなマス目の経路を、見通せる範囲で直線につなぎ直して滑らかにする */
export function smoothPath(g: OccupancyGrid, path: [number, number][]): [number, number][] {
  if (path.length < 3) return path;
  const out = [path[0]];
  let i = 0;
  while (i < path.length - 1) {
    let j = path.length - 1;
    while (j > i + 1 && !lineOfSight(g, path[i], path[j])) j--;
    out.push(path[j]);
    i = j;
  }
  return out;
}
