/** 点群。各属性は点の順番（＝測定順）に並んだ配列 */
export type PointCloud = {
  count: number;
  /** x, y, z, x, y, z, ...（単位 m、Y が上） */
  positions: Float32Array;
  /** r, g, b, ...（0-255）。カメラ画像で着色された色 */
  colors: Uint8Array | null;
  /** 反射強度（0-1） */
  intensity: Float32Array | null;
  /** どのスキャン地点で測った点か */
  scanId: Uint8Array | null;
};

/** スキャナを置いた地点 */
export type Station = { id: number; position: [number, number, number] };

export type LoadedScan = {
  name: string;
  cloud: PointCloud;
  stations: Station[];
};

export type Vec3 = [number, number, number];
