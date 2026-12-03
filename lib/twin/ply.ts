import type { PointCloud, Station } from "./types";

// PLY（Polygon File Format）は点群でよく使われるファイル形式。
// テキストのヘッダで「どんな属性が何バイトで並ぶか」を宣言し、その後に本体が続く。
// iPhone の LiDAR スキャンアプリや CloudCompare などからも書き出せる。

type ScalarType = { size: number; read: (dv: DataView, offset: number, le: boolean) => number };

const SCALAR_TYPES: Record<string, ScalarType> = {
  char: { size: 1, read: (dv, o) => dv.getInt8(o) },
  uchar: { size: 1, read: (dv, o) => dv.getUint8(o) },
  short: { size: 2, read: (dv, o, le) => dv.getInt16(o, le) },
  ushort: { size: 2, read: (dv, o, le) => dv.getUint16(o, le) },
  int: { size: 4, read: (dv, o, le) => dv.getInt32(o, le) },
  uint: { size: 4, read: (dv, o, le) => dv.getUint32(o, le) },
  float: { size: 4, read: (dv, o, le) => dv.getFloat32(o, le) },
  double: { size: 8, read: (dv, o, le) => dv.getFloat64(o, le) },
};
const TYPE_ALIASES: Record<string, string> = {
  int8: "char",
  uint8: "uchar",
  int16: "short",
  uint16: "ushort",
  int32: "int",
  uint32: "uint",
  float32: "float",
  float64: "double",
};

type Property = { name: string; type: string; isList: boolean };
type Element = { name: string; count: number; props: Property[] };

const resolveType = (t: string) => {
  const name = TYPE_ALIASES[t] ?? t;
  if (!SCALAR_TYPES[name]) throw new Error(`未対応の型です: ${t}`);
  return name;
};

const COLOR_NAMES = [
  ["red", "green", "blue"],
  ["r", "g", "b"],
  ["diffuse_red", "diffuse_green", "diffuse_blue"],
];
const INTENSITY_NAMES = ["intensity", "scalar_intensity", "reflectance", "scalar_reflectance"];
const SCAN_NAMES = ["scan_id", "scanid", "scan", "scalar_scan_id"];

export type PlyResult = { cloud: PointCloud; stations: Station[]; comments: string[] };

export function parsePly(buffer: ArrayBuffer): PlyResult {
  const bytes = new Uint8Array(buffer);
  const headText = new TextDecoder("latin1").decode(bytes.subarray(0, Math.min(bytes.length, 65536)));
  const endMatch = /end_header\r?\n/.exec(headText);
  if (!headText.startsWith("ply") || !endMatch) throw new Error("PLY ファイルではありません");
  const bodyStart = endMatch.index + endMatch[0].length;

  let format = "";
  const comments: string[] = [];
  const elements: Element[] = [];
  for (const raw of headText.slice(0, endMatch.index).split(/\r?\n/)) {
    const tok = raw.trim().split(/\s+/);
    if (tok[0] === "format") format = tok[1];
    else if (tok[0] === "comment" || tok[0] === "obj_info") comments.push(raw.trim().slice(tok[0].length + 1));
    else if (tok[0] === "element") elements.push({ name: tok[1], count: Number(tok[2]), props: [] });
    else if (tok[0] === "property") {
      const el = elements.at(-1);
      if (!el) throw new Error("ヘッダが不正です（element より前に property があります）");
      if (tok[1] === "list") el.props.push({ name: tok[4], type: resolveType(tok[3]), isList: true });
      else el.props.push({ name: tok[2], type: resolveType(tok[1]), isList: false });
    }
  }

  const vertexIndex = elements.findIndex((e) => e.name === "vertex");
  if (vertexIndex < 0) throw new Error("vertex 要素がありません");
  const vertex = elements[vertexIndex];
  if (vertex.props.some((p) => p.isList)) throw new Error("vertex に list 型の属性があるファイルは未対応です");

  const names = vertex.props.map((p) => p.name.toLowerCase());
  const idx = (n: string) => names.indexOf(n);
  const ix = idx("x");
  const iy = idx("y");
  const iz = idx("z");
  if (ix < 0 || iy < 0 || iz < 0) throw new Error("x / y / z 属性がありません");
  const colorIdx = COLOR_NAMES.map((set) => set.map(idx)).find((set) => set.every((i) => i >= 0)) ?? null;
  const intensityIdx = INTENSITY_NAMES.map(idx).find((i) => i >= 0) ?? -1;
  const scanIdx = SCAN_NAMES.map(idx).find((i) => i >= 0) ?? -1;

  const n = vertex.count;
  const positions = new Float32Array(n * 3);
  const colors = colorIdx ? new Uint8Array(n * 3) : null;
  const intensity = intensityIdx >= 0 ? new Float32Array(n) : null;
  const scanId = scanIdx >= 0 ? new Uint8Array(n) : null;
  const colorScale = colorIdx && vertex.props[colorIdx[0]].type.startsWith("float") ? 255 : 1;
  const values = new Float64Array(vertex.props.length);

  const store = (i: number) => {
    positions[i * 3] = values[ix];
    positions[i * 3 + 1] = values[iy];
    positions[i * 3 + 2] = values[iz];
    if (colors && colorIdx) {
      for (let c = 0; c < 3; c++) colors[i * 3 + c] = Math.max(0, Math.min(255, values[colorIdx[c]] * colorScale));
    }
    if (intensity) intensity[i] = values[intensityIdx];
    if (scanId) scanId[i] = values[scanIdx];
  };

  if (format === "ascii") {
    const lines = new TextDecoder().decode(bytes.subarray(bodyStart)).split(/\r?\n/);
    // vertex より前の要素は 1 要素 = 1 行なので読み飛ばす
    let line = elements.slice(0, vertexIndex).reduce((s, e) => s + e.count, 0);
    for (let i = 0; i < n; i++, line++) {
      const tok = (lines[line] ?? "").trim().split(/\s+/);
      for (let p = 0; p < values.length; p++) values[p] = Number(tok[p]);
      store(i);
    }
  } else if (format === "binary_little_endian" || format === "binary_big_endian") {
    const le = format === "binary_little_endian";
    const dv = new DataView(buffer);
    let offset = bodyStart;
    for (const e of elements.slice(0, vertexIndex)) {
      if (e.props.some((p) => p.isList)) throw new Error("vertex より前に list 型の要素があるファイルは未対応です");
      offset += e.count * e.props.reduce((s, p) => s + SCALAR_TYPES[p.type].size, 0);
    }
    const readers = vertex.props.map((p) => SCALAR_TYPES[p.type]);
    const stride = readers.reduce((s, r) => s + r.size, 0);
    if (offset + stride * n > buffer.byteLength) throw new Error("ファイルが途中で切れています");
    for (let i = 0; i < n; i++) {
      let o = offset + i * stride;
      for (let p = 0; p < readers.length; p++) {
        values[p] = readers[p].read(dv, o, le);
        o += readers[p].size;
      }
      store(i);
    }
  } else {
    throw new Error(`未対応のフォーマットです: ${format}`);
  }

  // 反射強度は機種ごとに範囲が違う（0-1, 0-255, 0-65535 など）ので 0-1 にそろえる
  if (intensity) {
    let max = 0;
    for (let i = 0; i < n; i++) max = Math.max(max, intensity[i]);
    if (max > 1) for (let i = 0; i < n; i++) intensity[i] /= max;
  }

  // このデモのサンプルは「comment station <id> <x> <y> <z>」でスキャン地点を記録している
  const stations: Station[] = [];
  for (const c of comments) {
    const m = /^station\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)/.exec(c);
    if (m) stations.push({ id: Number(m[1]), position: [Number(m[2]), Number(m[3]), Number(m[4])] });
  }

  return { cloud: { count: n, positions, colors, intensity, scanId }, stations, comments };
}
