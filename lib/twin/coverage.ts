import { CELL_FREE, CELL_INFLATED, lineOfSight, smoothPath, toWorld, walkable, type OccupancyGrid } from "./occupancy";

// 網羅走行（カバレッジ・パス・プランニング）: お掃除ロボットのように、床のすみずみを
// 塗りつぶすように走る経路を作る。ここでは代表的な「ブストロフェドン（牛耕式）」
// = 畑を耕す牛のように、一定の幅のレーンを行ったり来たりする方式を使う。

/** レーンを往復する向き。x = 画面の横方向に往復、z = 縦方向に往復 */
export type LaneAxis = "x" | "z";

export type CoveragePlan = {
  /** ロボットの中心が通る経路（ワールド座標 x, z） */
  path: [number, number][];
  /** 走行距離 [m] */
  length: number;
  /** 掃除される順に並べた床のマス（グリッドのインデックス） */
  order: Int32Array;
  /** order[i] のマスが掃除されたときの走行距離 [m] */
  at: Float32Array;
  /** 最後まで掃除されずに残る床のマス */
  missed: Int32Array;
  /** 床（障害物・未計測を除く）の面積 [m²] */
  floorArea: number;
  coveredArea: number;
};

const isFloor = (c: number) => c === CELL_FREE || c === CELL_INFLATED;

/**
 * 幅優先探索で、from から「isTarget が真になる最も近いマス」までの経路を求める。
 * 斜め移動は A* と同じく、障害物の角をすり抜けない場合だけ許す
 */
function bfs(g: OccupancyGrid, from: number, isTarget: (k: number) => boolean): number[] | null {
  const came = new Int32Array(g.nx * g.nz).fill(-1);
  came[from] = from;
  const queue = [from];
  for (let qi = 0; qi < queue.length; qi++) {
    const k = queue[qi];
    if (isTarget(k)) {
      const path: number[] = [];
      for (let c = k; ; c = came[c]) {
        path.push(c);
        if (c === from) break;
      }
      return path.reverse();
    }
    const cx = k % g.nx;
    const cz = Math.floor(k / g.nx);
    for (let dz = -1; dz <= 1; dz++) {
      for (let dx = -1; dx <= 1; dx++) {
        if (!dx && !dz) continue;
        if (!walkable(g, cx + dx, cz + dz)) continue;
        if (dx && dz && (!walkable(g, cx + dx, cz) || !walkable(g, cx, cz + dz))) continue;
        const nk = (cz + dz) * g.nx + cx + dx;
        if (came[nk] >= 0) continue;
        came[nk] = k;
        queue.push(nk);
      }
    }
  }
  return null;
}

/**
 * ドック（スタート地点）から、通れる床をできるだけすべて掃除する経路を作る。
 * dock が null のときは、地図の端にある通れるマスから始める
 */
export function planCoverage(
  g: OccupancyGrid,
  dock: [number, number] | null,
  robotRadius: number,
  axis: LaneAxis,
): CoveragePlan | null {
  const { nx, nz, cell } = g;
  const idx = (cx: number, cz: number) => cz * nx + cx;
  const xy = (k: number): [number, number] => [k % nx, Math.floor(k / nx)];

  // 1. 床をロボットの直径ぶんの大きなマス（ブロック）に分け、各ブロックで立ち寄る点を決める
  const k = Math.max(1, Math.floor((2 * robotRadius) / cell + 1e-6));
  const BX = Math.ceil(nx / k);
  const BZ = Math.ceil(nz / k);
  const rep = new Int32Array(BX * BZ).fill(-1);
  for (let bj = 0; bj < BZ; bj++) {
    for (let bi = 0; bi < BX; bi++) {
      const mx = bi * k + (k - 1) / 2;
      const mz = bj * k + (k - 1) / 2;
      let best = -1;
      let bestD = Infinity;
      for (let cz = bj * k; cz < Math.min(nz, (bj + 1) * k); cz++) {
        for (let cx = bi * k; cx < Math.min(nx, (bi + 1) * k); cx++) {
          const d = (cx - mx) ** 2 + (cz - mz) ** 2;
          if (walkable(g, cx, cz) && d < bestD) {
            bestD = d;
            best = idx(cx, cz);
          }
        }
      }
      rep[bj * BX + bi] = best;
    }
  }

  // 2. スタート地点を決め、そこから行けないブロックは対象外にする（閉じ込められた場所には行けない）
  let start = dock ? idx(dock[0], dock[1]) : -1;
  if (start < 0) start = rep.find((r) => r >= 0) ?? -1;
  if (start < 0 || !walkable(g, ...xy(start))) return null;
  const reachable = new Uint8Array(nx * nz);
  bfs(g, start, (c) => {
    reachable[c] = 1;
    return false;
  });
  const owner = new Int32Array(nx * nz).fill(-1);
  let remaining = 0;
  for (let b = 0; b < rep.length; b++) {
    if (rep[b] >= 0 && !reachable[rep[b]]) rep[b] = -1;
    if (rep[b] >= 0) {
      owner[rep[b]] = b;
      remaining++;
    }
  }

  // 3. ブロックをたどる。基本は同じレーンをまっすぐ進み、行き止まりで隣のレーンに移って向きを反転する
  const visited = new Uint8Array(rep.length);
  const route: number[] = [start];
  const jumpTo = (isTarget: (c: number) => boolean) => {
    const p = bfs(g, route[route.length - 1], isTarget);
    if (!p) return -1;
    route.push(...smoothPath(g, p.map(xy)).slice(1).map(([cx, cz]) => idx(cx, cz)));
    return p[p.length - 1];
  };
  const startBlock = Math.floor(xy(start)[1] / k) * BX + Math.floor(xy(start)[0] / k);
  let cur = rep[startBlock] >= 0 ? jumpTo((c) => c === rep[startBlock]) : jumpTo((c) => owner[c] >= 0);
  let dir = 1; // レーンを進む向き
  let side = 1; // 次のレーンに移る向き
  while (cur >= 0) {
    const b = owner[cur];
    visited[b] = 1;
    remaining--;
    if (!remaining) break;
    const bi = b % BX;
    const bj = Math.floor(b / BX);
    const neighbor = (along: number, cross: number) => {
      const i = bi + (axis === "x" ? along : cross);
      const j = bj + (axis === "x" ? cross : along);
      if (i < 0 || j < 0 || i >= BX || j >= BZ) return -1;
      const nb = j * BX + i;
      return rep[nb] >= 0 && !visited[nb] && lineOfSight(g, xy(cur), xy(rep[nb])) ? nb : -1;
    };
    let next = neighbor(dir, 0);
    if (next < 0 && (next = neighbor(0, side)) >= 0) dir = -dir;
    else if (next < 0 && (next = neighbor(0, -side)) >= 0) {
      dir = -dir;
      side = -side;
    } else if (next < 0 && (next = neighbor(-dir, 0)) >= 0) dir = -dir;
    if (next >= 0) {
      cur = rep[next];
      route.push(cur);
    } else {
      // 周りが掃除済みか壁なら、まだ掃除していない最寄りのブロックへ移動する
      cur = jumpTo((c) => owner[c] >= 0 && !visited[owner[c]]);
    }
  }

  const path = route.map((c) => toWorld(g, ...xy(c)));

  // 4. 経路に沿ってロボットの円を動かし、各マスが「走行距離いくつの時点で」掃除されたかを記録する
  const at = new Float32Array(nx * nz).fill(Infinity);
  const r2 = robotRadius * robotRadius;
  const span = Math.ceil(robotRadius / cell);
  const stamp = (x: number, z: number, dist: number) => {
    const cx0 = Math.floor((x - g.originX) / cell);
    const cz0 = Math.floor((z - g.originZ) / cell);
    for (let cz = Math.max(0, cz0 - span); cz <= Math.min(nz - 1, cz0 + span); cz++) {
      for (let cx = Math.max(0, cx0 - span); cx <= Math.min(nx - 1, cx0 + span); cx++) {
        const c = idx(cx, cz);
        if (at[c] !== Infinity || !isFloor(g.cells[c])) continue;
        const [wx, wz] = toWorld(g, cx, cz);
        if ((wx - x) ** 2 + (wz - z) ** 2 <= r2) at[c] = dist;
      }
    }
  };
  let length = 0;
  stamp(path[0][0], path[0][1], 0);
  for (let i = 1; i < path.length; i++) {
    const [ax, az] = path[i - 1];
    const [bx, bz] = path[i];
    const len = Math.hypot(bx - ax, bz - az);
    const steps = Math.max(1, Math.ceil(len / (cell / 2)));
    for (let s = 1; s <= steps; s++) stamp(ax + ((bx - ax) * s) / steps, az + ((bz - az) * s) / steps, length + (len * s) / steps);
    length += len;
  }

  const covered: number[] = [];
  const missed: number[] = [];
  for (let c = 0; c < at.length; c++) {
    if (!isFloor(g.cells[c])) continue;
    (at[c] === Infinity ? missed : covered).push(c);
  }
  covered.sort((a, b) => at[a] - at[b]);
  const cellArea = cell * cell;
  return {
    path,
    length,
    order: Int32Array.from(covered),
    at: Float32Array.from(covered, (c) => at[c]),
    missed: Int32Array.from(missed),
    floorArea: (covered.length + missed.length) * cellArea,
    coveredArea: covered.length * cellArea,
  };
}
