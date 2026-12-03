// サンプルデータ生成スクリプト
//
// 仮想のオフィス（8m x 6m x 2.8m）を、地上型 LiDAR スキャナで 3 地点から計測した
// 「ような」点群を作り、PLY 形式で書き出します。実機の LiDAR と同じ考え方で、
//   1. スキャナを水平方向に回転させながら、縦方向に並んだ角度でレーザーを撃つ
//   2. レーザーが最初に当たった面までの距離（＝ToF で測る距離）を求める
//   3. 距離・方位角・仰角（極座標）から xyz（直交座標）に変換する
// という手順で点を生成します。距離ノイズ、窓ガラスの反射欠け、まれな外れ値も再現します。
//
// 使い方: npm run generate:sample
// 出力  : public/samples/office-scan.ply, public/samples/*.png

import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";

const OUT_DIR = join(dirname(fileURLToPath(import.meta.url)), "..", "public", "samples");

// ---------- 乱数（毎回同じ結果になるようシード付き） ----------
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const rand = mulberry32(20261204);
const gauss = () => {
  const u = Math.max(rand(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
};
const hash = (a, b = 0) => {
  const s = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
  return s - Math.floor(s);
};
const clamp255 = (v) => Math.max(0, Math.min(255, Math.round(v)));

// ---------- 部屋の形状（座標は m、Y が上） ----------
const ROOM = { min: [-4, 0, -3], max: [4, 2.8, 3] };

// 窓ガラス（x = +4 の壁）: レーザーが透過して戻ってこない＝点が欠ける
const WINDOW = { z: [-1.5, 1.5], y: [0.9, 2.2] };

// 家具などの直方体 [xmin, ymin, zmin], [xmax, ymax, zmax]
const boxes = [];
const box = (min, max, material) => boxes.push({ min, max, material });

// 机 A / 机 B（天板・脚・幕板）
for (const [x0, x1] of [
  [-3.2, -1.6],
  [-1.2, 0.4],
]) {
  box([x0, 0.7, -2.9], [x1, 0.74, -2.1], "desk");
  box([x0, 0, -2.9], [x1, 0.7, -2.86], "deskPanel");
  box([x0, 0, -2.2], [x0 + 0.05, 0.7, -2.15], "deskPanel");
  box([x1 - 0.05, 0, -2.2], [x1, 0.7, -2.15], "deskPanel");
}
box([-2.6, 0.74, -2.75], [-2.1, 1.1, -2.7], "monitor");
box([-0.6, 0.74, -2.75], [-0.1, 1.1, -2.7], "monitor");
// 会議テーブル
box([1.0, 0.7, -0.6], [2.6, 0.74, 0.6], "desk");
box([1.7, 0, -0.1], [1.9, 0.7, 0.1], "deskPanel");
// 本棚・柱・キャビネット・ソファ・観葉植物
box([2.8, 0, -2.95], [3.95, 1.9, -2.5], "shelf");
box([-0.3, 0, 0.9], [0.3, 2.8, 1.5], "pillar");
box([-3.95, 0, 1.6], [-3.4, 1.1, 2.95], "cabinet");
box([1.2, 0, 2.2], [3.2, 0.45, 2.95], "sofa");
box([1.2, 0.45, 2.75], [3.2, 0.85, 2.95], "sofa");
box([-1.6, 0, 2.5], [-1.3, 1.2, 2.8], "plant");

// ---------- 材質: 色（カメラで撮った色の代わり）と反射率 ----------
function sunsetPoster(u, v) {
  // u, v: 0..1（ポスター内の位置、v は上向き）
  if (v < 0.35) {
    const ripple = Math.sin(u * 60 + v * 20) * 10;
    return [40 + ripple, 70 + v * 120 + ripple, 120 + v * 150];
  }
  const sun = Math.hypot(u - 0.62, v - 0.55);
  if (sun < 0.12) return [255, 220, 120];
  const mountain = 0.35 + 0.18 * Math.abs(Math.sin(u * 7)) * (1 - u * 0.4);
  if (v < mountain) return [60, 50 + u * 30, 80];
  return [250 - v * 80, 140 + v * 40, 90 + v * 140];
}

function colorAndReflectance(material, p) {
  const [x, y, z] = p;
  switch (material) {
    case "floor": {
      // 会議スペースのラグ
      if (x > 0.6 && x < 3.0 && z > -1.2 && z < 1.2) {
        const stripe = Math.floor((x - 0.6) / 0.3) % 2 === 0 ? 0 : 15;
        return { rgb: [70 + stripe, 95 + stripe, 125 + stripe], r: 0.35 };
      }
      // フローリング（幅 20cm の板）
      const plank = Math.floor((z + 3) / 0.2);
      const shade = hash(plank, Math.floor((x + 4 + hash(plank) * 1.2) / 1.2)) * 35;
      const grain = Math.sin(x * 40 + hash(plank) * 10) * 6;
      return { rgb: [165 + shade + grain, 120 + shade * 0.8 + grain, 80 + shade * 0.5], r: 0.45 };
    }
    case "ceiling": {
      // 1.2m 間隔の照明パネル
      const lx = ((x + 4) % 2.0) / 2.0;
      const lz = ((z + 3) % 2.0) / 2.0;
      const light = lx > 0.3 && lx < 0.7 && lz > 0.3 && lz < 0.7;
      return light ? { rgb: [255, 255, 245], r: 0.9 } : { rgb: [232, 232, 230], r: 0.75 };
    }
    case "wall": {
      if (y < 0.1) return { rgb: [90, 90, 95], r: 0.3 }; // 巾木
      // x = -4 の壁にポスター
      if (x < -3.99 && z > -1.0 && z < 0.6 && y > 1.2 && y < 2.0) {
        return { rgb: sunsetPoster((0.6 - z) / 1.6, (y - 1.2) / 0.8), r: 0.5 };
      }
      // z = +3 の壁にドア
      if (z > 2.99 && x > -2.6 && x < -1.6 && y < 2.1) {
        const frame = x < -2.55 || x > -1.65 || y > 2.05;
        return { rgb: frame ? [90, 60, 40] : [150, 100, 60], r: 0.4 };
      }
      // z = +3 の壁にホワイトボード
      if (z > 2.99 && x > -0.8 && x < 1.0 && y > 0.9 && y < 2.0) {
        const line1 = Math.abs(y - (1.7 + 0.08 * Math.sin(x * 9))) < 0.012;
        const line2 = Math.abs(y - (1.35 + 0.15 * Math.sin(x * 4 + 1))) < 0.012;
        if (line1) return { rgb: [30, 60, 200], r: 0.6 };
        if (line2) return { rgb: [210, 40, 40], r: 0.6 };
        return { rgb: [250, 250, 250], r: 0.85 };
      }
      return { rgb: [232 - y * 8, 226 - y * 8, 214 - y * 6], r: 0.7 };
    }
    case "desk":
      return { rgb: [205, 170, 125], r: 0.55 };
    case "deskPanel":
      return { rgb: [110, 110, 115], r: 0.4 };
    case "monitor":
      return { rgb: [22, 22, 28], r: 0.08 }; // 黒い面は反射が弱い
    case "shelf": {
      // 前面（z = -2.5）には本が並ぶ
      if (z > -2.51 && y > 0.05) {
        const row = Math.floor(y / 0.38);
        const book = Math.floor((x + 4) / 0.06);
        const h = hash(book, row);
        const palette = [
          [180, 40, 40],
          [40, 90, 160],
          [230, 190, 60],
          [40, 130, 80],
          [220, 220, 210],
        ];
        const c = palette[Math.floor(h * palette.length)];
        const gap = (y % 0.38) > 0.33;
        return { rgb: gap ? [60, 60, 65] : c, r: 0.45 };
      }
      return { rgb: [85, 85, 95], r: 0.4 };
    }
    case "pillar":
      return { rgb: [182 + hash(x * 9, y * 9) * 12, 180, 172], r: 0.6 };
    case "cabinet":
      return { rgb: [120, 132, 145], r: 0.5 };
    case "sofa":
      return { rgb: [55, 85, 150], r: 0.3 };
    case "plant":
      return { rgb: [50 + hash(x * 31, y * 17) * 40, 120 + hash(y * 23, z * 7) * 60, 55], r: 0.35 };
    default:
      return { rgb: [128, 128, 128], r: 0.5 };
  }
}

// ---------- レイキャスト（レーザー 1 本が最初に当たる面を求める） ----------
function intersectRoomInterior(o, d) {
  // 部屋の内側から外へ出るときの面 = 壁・床・天井
  let tBest = Infinity;
  let axisBest = -1;
  for (let a = 0; a < 3; a++) {
    if (Math.abs(d[a]) < 1e-12) continue;
    const bound = d[a] > 0 ? ROOM.max[a] : ROOM.min[a];
    const t = (bound - o[a]) / d[a];
    if (t > 0 && t < tBest) {
      tBest = t;
      axisBest = a;
    }
  }
  return { t: tBest, axis: axisBest };
}

function intersectBox(o, d, b) {
  // スラブ法による直方体との交差判定
  let tmin = -Infinity;
  let tmax = Infinity;
  let axis = -1;
  for (let a = 0; a < 3; a++) {
    if (Math.abs(d[a]) < 1e-12) {
      if (o[a] < b.min[a] || o[a] > b.max[a]) return null;
      continue;
    }
    let t1 = (b.min[a] - o[a]) / d[a];
    let t2 = (b.max[a] - o[a]) / d[a];
    if (t1 > t2) [t1, t2] = [t2, t1];
    if (t1 > tmin) {
      tmin = t1;
      axis = a;
    }
    tmax = Math.min(tmax, t2);
    if (tmin > tmax) return null;
  }
  if (tmin <= 0) return null;
  return { t: tmin, axis };
}

function castRay(o, d) {
  let hit = intersectRoomInterior(o, d);
  let material = hit.axis === 1 ? (d[1] < 0 ? "floor" : "ceiling") : "wall";
  for (const b of boxes) {
    const h = intersectBox(o, d, b);
    if (h && h.t < hit.t) {
      hit = h;
      material = b.material;
    }
  }
  if (!Number.isFinite(hit.t)) return null;
  const p = [o[0] + d[0] * hit.t, o[1] + d[1] * hit.t, o[2] + d[2] * hit.t];
  // 窓ガラス: 透過して戻ってこない
  if (material === "wall" && hit.axis === 0 && d[0] > 0) {
    if (p[2] > WINDOW.z[0] && p[2] < WINDOW.z[1] && p[1] > WINDOW.y[0] && p[1] < WINDOW.y[1]) {
      return null;
    }
  }
  const normal = [0, 0, 0];
  normal[hit.axis] = d[hit.axis] > 0 ? -1 : 1;
  return { t: hit.t, p, material, normal };
}

// ---------- スキャン ----------
const STATIONS = [
  [-1.6, 1.2, -0.6],
  [2.0, 1.2, 1.5],
  [-2.6, 1.2, 1.9],
];
const H_STEP = 0.75; // 水平方向の角度分解能（度）
const V_MIN = -78;
const V_MAX = 86;
const V_STEP = 0.75; // 垂直方向の角度分解能（度）
const MIN_RANGE = 0.35; // スキャナ本体の死角
const deg = Math.PI / 180;

const pts = [];
STATIONS.forEach((o, scanId) => {
  // 外側ループ = 水平回転（実機の回転式スキャナと同じ測定順）
  for (let h = 0; h < 360; h += H_STEP) {
    const az = (h + scanId * 13) * deg;
    for (let v = V_MIN; v <= V_MAX; v += V_STEP) {
      const el = v * deg;
      const d = [Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az)];
      const hit = castRay(o, d);
      if (!hit || hit.t < MIN_RANGE) continue;

      // 距離ノイズ（遠いほど大きい）と、まれに起きる外れ値（混在画素など）
      let range = hit.t + gauss() * (0.003 + 0.0015 * hit.t);
      if (rand() < 0.0015) range = MIN_RANGE + rand() * (hit.t - MIN_RANGE);

      // 極座標 → 直交座標
      const p = [o[0] + d[0] * range, o[1] + d[1] * range, o[2] + d[2] * range];
      const { rgb, r } = colorAndReflectance(hit.material, hit.p);
      // 反射強度: 反射率 × 入射角の余弦 × 距離による減衰
      const cosI = Math.abs(d[0] * hit.normal[0] + d[1] * hit.normal[1] + d[2] * hit.normal[2]);
      const intensity = (r * (0.25 + 0.75 * cosI)) / (1 + 0.015 * range * range);
      pts.push({
        p,
        rgb: rgb.map((c) => clamp255(c + gauss() * 4)),
        intensity: clamp255(intensity * 255 + gauss() * 3),
        scanId,
      });
    }
  }
});

// ---------- PLY（binary_little_endian）で書き出し ----------
const header = [
  "ply",
  "format binary_little_endian 1.0",
  "comment digitaltwin-demo synthetic LiDAR scan (units: meters, Y-up)",
  ...STATIONS.map((s, i) => `comment station ${i} ${s[0]} ${s[1]} ${s[2]}`),
  `element vertex ${pts.length}`,
  "property float x",
  "property float y",
  "property float z",
  "property uchar red",
  "property uchar green",
  "property uchar blue",
  "property uchar intensity",
  "property uchar scan_id",
  "end_header",
  "",
].join("\n");

const STRIDE = 12 + 5;
const body = Buffer.alloc(pts.length * STRIDE);
pts.forEach((pt, i) => {
  const o = i * STRIDE;
  body.writeFloatLE(pt.p[0], o);
  body.writeFloatLE(pt.p[1], o + 4);
  body.writeFloatLE(pt.p[2], o + 8);
  body.writeUInt8(pt.rgb[0], o + 12);
  body.writeUInt8(pt.rgb[1], o + 13);
  body.writeUInt8(pt.rgb[2], o + 14);
  body.writeUInt8(pt.intensity, o + 15);
  body.writeUInt8(pt.scanId, o + 16);
});

mkdirSync(OUT_DIR, { recursive: true });
writeFileSync(join(OUT_DIR, "office-scan.ply"), Buffer.concat([Buffer.from(header, "ascii"), body]));
console.log(`office-scan.ply: ${pts.length.toLocaleString()} points from ${STATIONS.length} stations`);

// ---------- 貼り付け用のサンプル画像（PNG） ----------
const CRC_TABLE = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
function crc32(buf) {
  let c = 0xffffffff;
  for (const b of buf) c = CRC_TABLE[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
}
function writePng(name, w, h, pixel) {
  const raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++) {
    raw[y * (w * 3 + 1)] = 0;
    for (let x = 0; x < w; x++) {
      const [r, g, b] = pixel(x, y);
      const o = y * (w * 3 + 1) + 1 + x * 3;
      raw[o] = clamp255(r);
      raw[o + 1] = clamp255(g);
      raw[o + 2] = clamp255(b);
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // RGB
  const png = Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk("IHDR", ihdr),
    chunk("IDAT", deflateSync(raw)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
  writeFileSync(join(OUT_DIR, name), png);
  console.log(`${name}: ${w}x${h}`);
}

// 壁に貼るポスター写真の代わり
writePng("poster.png", 640, 400, (x, y) => sunsetPoster(x / 640, 1 - y / 400));
// 床に貼るタイルカーペットの写真の代わり
writePng("carpet.png", 256, 256, (x, y) => {
  const tile = (Math.floor(x / 128) + Math.floor(y / 128)) % 2;
  const fiber = Math.sin(tile ? x * 0.9 : y * 0.9) * 8 + hash(x, y) * 14;
  return tile ? [96 + fiber, 104 + fiber, 112 + fiber] : [70 + fiber, 78 + fiber, 92 + fiber];
});
