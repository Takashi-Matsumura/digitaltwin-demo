import type { DetectedPlane } from "./ransac";
import type { PointCloud } from "./types";

// テクスチャベイク: 平面の近くにある点の色を、平面に貼る画像のピクセルへ書き込む。
// 実際のデジタルツインでも、LiDAR の点やカメラ写真の色を面（メッシュ）の画像に焼き付けて、
// 少ないデータで見た目のよい 3D モデルを作る。

const PX_PER_METER = 50; // 2cm = 1 ピクセル
const MAX_SIZE = 1024;

export function bakePlaneTexture(cloud: PointCloud, plane: DetectedPlane, threshold: number): HTMLCanvasElement {
  const scale = Math.min(PX_PER_METER, MAX_SIZE / Math.max(plane.width, plane.height));
  const W = Math.max(2, Math.ceil(plane.width * scale));
  const H = Math.max(2, Math.ceil(plane.height * scale));
  const sum = new Float32Array(W * H * 3);
  const cnt = new Uint16Array(W * H);
  const { normal: n, d, u, v } = plane;
  const p = cloud.positions;

  for (let i = 0; i < cloud.count; i++) {
    const x = p[i * 3];
    const y = p[i * 3 + 1];
    const z = p[i * 3 + 2];
    if (Math.abs(n[0] * x + n[1] * y + n[2] * z + d) > threshold) continue;
    const s = u[0] * x + u[1] * y + u[2] * z;
    const t = v[0] * x + v[1] * y + v[2] * z;
    if (s < plane.sMin || s > plane.sMax || t < plane.tMin || t > plane.tMax) continue;
    const px = Math.min(W - 1, Math.floor(((s - plane.sMin) / plane.width) * W));
    const py = Math.min(H - 1, Math.floor(((plane.tMax - t) / plane.height) * H)); // 画像は上が 0
    const k = py * W + px;
    if (cloud.colors) {
      sum[k * 3] += cloud.colors[i * 3];
      sum[k * 3 + 1] += cloud.colors[i * 3 + 1];
      sum[k * 3 + 2] += cloud.colors[i * 3 + 2];
    } else {
      const g = (cloud.intensity ? cloud.intensity[i] : 0.7) * 255;
      sum[k * 3] += g;
      sum[k * 3 + 1] += g;
      sum[k * 3 + 2] += g;
    }
    if (cnt[k] < 65535) cnt[k]++;
  }

  const rgb = new Float32Array(W * H * 3);
  let filled = new Uint8Array(W * H);
  for (let k = 0; k < W * H; k++) {
    if (!cnt[k]) continue;
    for (let c = 0; c < 3; c++) rgb[k * 3 + c] = sum[k * 3 + c] / cnt[k];
    filled[k] = 1;
  }
  // 点と点のすき間（穴）を、周りの色で少しずつ埋める
  for (let iter = 0; iter < 8; iter++) {
    const next = new Uint8Array(filled);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const k = y * W + x;
        if (filled[k]) continue;
        let r = 0;
        let g = 0;
        let b = 0;
        let m = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const xx = x + dx;
            const yy = y + dy;
            if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
            const kk = yy * W + xx;
            if (!filled[kk]) continue;
            r += rgb[kk * 3];
            g += rgb[kk * 3 + 1];
            b += rgb[kk * 3 + 2];
            m++;
          }
        }
        if (m) {
          rgb[k * 3] = r / m;
          rgb[k * 3 + 1] = g / m;
          rgb[k * 3 + 2] = b / m;
          next[k] = 1;
        }
      }
    }
    filled = next;
  }

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(W, H);
  for (let k = 0; k < W * H; k++) {
    // 点が無かった場所（窓や死角）は半透明の格子模様にして「データ無し」とわかるようにする
    const empty = !filled[k];
    const checker = ((Math.floor((k % W) / 8) + Math.floor(k / W / 8)) % 2) * 30;
    img.data[k * 4] = empty ? 90 + checker : rgb[k * 3];
    img.data[k * 4 + 1] = empty ? 90 + checker : rgb[k * 3 + 1];
    img.data[k * 4 + 2] = empty ? 100 + checker : rgb[k * 3 + 2];
    img.data[k * 4 + 3] = empty ? 110 : 255;
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}
