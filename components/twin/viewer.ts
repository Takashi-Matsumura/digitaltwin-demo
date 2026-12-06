import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { CELL_INFLATED, CELL_OBSTACLE, CELL_UNKNOWN, type OccupancyGrid, type VirtualObstacle } from "@/lib/twin/occupancy";
import type { DetectedPlane } from "@/lib/twin/ransac";
import type { PointCloud, Station } from "@/lib/twin/types";

export type ClickTarget = "none" | "plane" | "floor";

type RobotAnim = { points: THREE.Vector3[]; seg: number; along: number; travelled: number; speed: number; pause: number };

/** 網羅走行で、走行距離に合わせて掃除済みのマスを塗っていくための情報 */
export type CoverageReveal = { order: Int32Array; at: Float32Array; missed: Int32Array };
type RevealState = CoverageReveal & { data: Uint8Array; tex: THREE.DataTexture; next: number; finished: boolean };

const CLEANED_RGBA = [70, 150, 255, 150];
const MISSED_RGBA = [255, 60, 200, 210];

/** three.js の描画をまとめたクラス。React からはこのクラスのメソッドだけを呼ぶ */
export class TwinViewer {
  private readonly container: HTMLElement;
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly resizeObserver: ResizeObserver;

  private cloud: PointCloud | null = null;
  private points: THREE.Points | null = null;
  private readonly pointsMaterial = new THREE.PointsMaterial({ size: 0.025, vertexColors: true, transparent: true });
  private stations: Station[] = [];
  private readonly stationGroup = new THREE.Group();
  private readonly beam: THREE.Line;
  private scanAnim: { start: number; duration: number; onDone: () => void } | null = null;

  private readonly planeGroup = new THREE.Group();
  private readonly planeMeshes = new Map<number, THREE.Mesh>();
  private readonly bakedTextures = new Map<number, THREE.Texture>();
  private readonly textureLoader = new THREE.TextureLoader();

  private gridMesh: THREE.Mesh | null = null;
  private grid: OccupancyGrid | null = null;
  private coverageMesh: THREE.Mesh | null = null;
  private reveal: RevealState | null = null;
  private pathLine: THREE.Line | null = null;
  private readonly markerGroup = new THREE.Group();
  private readonly obstacleGroup = new THREE.Group();
  private readonly robot: THREE.Group;
  private robotAnim: RobotAnim | null = null;
  private readonly timer = new THREE.Timer();

  clickTarget: ClickTarget = "none";
  onPlaneClick: (id: number | null) => void = () => {};
  onFloorClick: (x: number, z: number) => void = () => {};
  private downAt: { x: number; y: number } | null = null;

  constructor(container: HTMLElement) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0x0b0f17);
    container.appendChild(this.renderer.domElement);

    this.camera = new THREE.PerspectiveCamera(55, 1, 0.05, 200);
    this.camera.position.set(6, 9, 9);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.495;

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 1.6));
    const sun = new THREE.DirectionalLight(0xffffff, 1.4);
    sun.position.set(4, 10, 6);
    this.scene.add(sun);
    const helper = new THREE.GridHelper(30, 30, 0x2a3446, 0x1a2130);
    helper.position.y = -0.01;
    this.scene.add(helper);

    this.beam = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
      new THREE.LineBasicMaterial({ color: 0xff3355 }),
    );
    this.beam.visible = false;
    this.robot = this.createRobot();
    this.robot.visible = false;
    this.scene.add(this.stationGroup, this.beam, this.planeGroup, this.markerGroup, this.obstacleGroup, this.robot);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();

    const el = this.renderer.domElement;
    el.addEventListener("pointerdown", this.handlePointerDown);
    el.addEventListener("pointerup", this.handlePointerUp);
    this.timer.connect(document);
    this.renderer.setAnimationLoop(this.tick);
  }

  dispose() {
    this.renderer.setAnimationLoop(null);
    this.timer.dispose();
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.scene.traverse((obj) => {
      const o = obj as THREE.Mesh;
      o.geometry?.dispose();
      const mats = Array.isArray(o.material) ? o.material : o.material ? [o.material] : [];
      mats.forEach((m) => m.dispose());
    });
    this.bakedTextures.forEach((t) => t.dispose());
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  // ---------- 点群 ----------

  setCloud(cloud: PointCloud | null, colors: Float32Array | null) {
    if (cloud !== this.cloud) {
      if (this.points) {
        this.scene.remove(this.points);
        this.points.geometry.dispose();
        this.points = null;
      }
      this.cloud = cloud;
      if (cloud) {
        const geom = new THREE.BufferGeometry();
        geom.setAttribute("position", new THREE.BufferAttribute(cloud.positions, 3));
        geom.setAttribute("color", new THREE.BufferAttribute(colors ?? new Float32Array(cloud.count * 3), 3));
        this.points = new THREE.Points(geom, this.pointsMaterial);
        this.scene.add(this.points);
      }
      this.stopScan();
    } else if (this.points && colors) {
      this.points.geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    }
  }

  setPointStyle(size: number, visible: boolean, opacity: number) {
    this.pointsMaterial.size = size;
    this.pointsMaterial.opacity = opacity;
    this.pointsMaterial.depthWrite = opacity >= 1;
    if (this.points) this.points.visible = visible;
  }

  setStations(stations: Station[], visible: boolean) {
    this.stations = stations;
    this.stationGroup.clear();
    stations.forEach((s) => {
      const tripod = new THREE.Mesh(
        new THREE.ConeGeometry(0.12, s.position[1], 3, 1, true),
        new THREE.MeshStandardMaterial({ color: 0x8899aa, wireframe: true }),
      );
      tripod.position.set(s.position[0], s.position[1] / 2, s.position[2]);
      const head = new THREE.Mesh(
        new THREE.CylinderGeometry(0.08, 0.08, 0.16, 16),
        new THREE.MeshStandardMaterial({ color: 0xffcc33, emissive: 0x332200 }),
      );
      head.position.set(...s.position);
      this.stationGroup.add(tripod, head);
    });
    this.stationGroup.visible = visible;
  }

  /** 測定順に点を表示していき、LiDAR が空間を走査する様子を再現する */
  playScan(durationMs: number, onDone: () => void) {
    if (!this.points) return;
    this.scanAnim = { start: performance.now(), duration: durationMs, onDone };
    this.beam.visible = true;
  }

  stopScan() {
    const done = this.scanAnim?.onDone;
    this.scanAnim = null;
    this.beam.visible = false;
    this.points?.geometry.setDrawRange(0, Infinity);
    done?.();
  }

  /** height より上を描かない（天井を外して中をのぞく）。null で解除 */
  setCeilingCut(height: number | null) {
    this.renderer.clippingPlanes = height === null ? [] : [new THREE.Plane(new THREE.Vector3(0, -1, 0), height)];
  }

  frame(min: [number, number, number], max: [number, number, number]) {
    const c = new THREE.Vector3((min[0] + max[0]) / 2, (min[1] + max[1]) / 2 - 0.5, (min[2] + max[2]) / 2);
    const size = Math.max(max[0] - min[0], max[2] - min[2], 2);
    this.controls.target.copy(c);
    this.camera.position.set(c.x + size * 0.55, c.y + size * 1.0, c.z + size * 0.95);
    this.controls.update();
  }

  // ---------- 平面（デジタルツインの面） ----------

  setPlanes(planes: DetectedPlane[], baked: Map<number, HTMLCanvasElement>) {
    this.planeMeshes.forEach((m) => {
      m.geometry.dispose();
      (m.material as THREE.Material).dispose();
    });
    this.planeMeshes.clear();
    this.planeGroup.clear();
    this.bakedTextures.forEach((t) => t.dispose());
    this.bakedTextures.clear();
    for (const p of planes) {
      const canvas = baked.get(p.id);
      const tex = canvas ? new THREE.CanvasTexture(canvas) : null;
      if (tex) {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = 4;
        this.bakedTextures.set(p.id, tex);
      }
      const mesh = new THREE.Mesh(
        new THREE.PlaneGeometry(p.width, p.height),
        new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true }),
      );
      const basis = new THREE.Matrix4().makeBasis(
        new THREE.Vector3(...p.u),
        new THREE.Vector3(...p.v),
        new THREE.Vector3(...p.normal),
      );
      mesh.quaternion.setFromRotationMatrix(basis);
      mesh.position.set(...p.center);
      mesh.userData.planeId = p.id;
      const outline = new THREE.LineSegments(
        new THREE.EdgesGeometry(mesh.geometry),
        new THREE.LineBasicMaterial({ color: 0xffdd00 }),
      );
      outline.visible = false;
      mesh.add(outline);
      this.planeMeshes.set(p.id, mesh);
      this.planeGroup.add(mesh);
    }
  }

  /** 平面に画像を貼る。url が null なら点群から焼いたテクスチャに戻す。tileMeters を指定すると繰り返し貼り */
  setPlaneImage(id: number, url: string | null, tileMeters: number | null) {
    const mesh = this.planeMeshes.get(id);
    if (!mesh) return;
    const mat = mesh.material as THREE.MeshBasicMaterial;
    const prev = mat.map;
    const release = () => {
      if (prev && !Array.from(this.bakedTextures.values()).includes(prev)) prev.dispose();
    };
    if (!url) {
      mat.map = this.bakedTextures.get(id) ?? null;
      mat.needsUpdate = true;
      release();
      return;
    }
    this.textureLoader.load(url, (tex) => {
      tex.colorSpace = THREE.SRGBColorSpace;
      if (tileMeters) {
        const geom = mesh.geometry as THREE.PlaneGeometry;
        tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
        tex.repeat.set(geom.parameters.width / tileMeters, geom.parameters.height / tileMeters);
      }
      mat.map = tex;
      mat.needsUpdate = true;
      release();
    });
  }

  setPlaneStyle(visible: boolean, selected: number | null) {
    this.planeGroup.visible = visible;
    this.planeMeshes.forEach((m, id) => {
      m.children[0].visible = id === selected;
    });
  }

  // ---------- シミュレーション ----------

  setGrid(grid: OccupancyGrid | null) {
    if (this.gridMesh) {
      this.scene.remove(this.gridMesh);
      this.gridMesh.geometry.dispose();
      const mat = this.gridMesh.material as THREE.MeshBasicMaterial;
      mat.map?.dispose();
      mat.dispose();
      this.gridMesh = null;
    }
    this.grid = grid;
    if (!grid) return;
    const data = new Uint8Array(grid.nx * grid.nz * 4);
    for (let cz = 0; cz < grid.nz; cz++) {
      for (let cx = 0; cx < grid.nx; cx++) {
        const c = grid.cells[cz * grid.nx + cx];
        // テクスチャの行 0 は奥（z が大きい側）になるので上下を反転して書く
        const o = ((grid.nz - 1 - cz) * grid.nx + cx) * 4;
        const rgba =
          c === CELL_OBSTACLE
            ? [230, 60, 70, 220]
            : c === CELL_INFLATED
              ? [240, 150, 60, 130]
              : c === CELL_UNKNOWN
                ? [90, 100, 120, 150]
                : [60, 200, 140, 45];
        data.set(rgba, o);
      }
    }
    const tex = new THREE.DataTexture(data, grid.nx, grid.nz, THREE.RGBAFormat);
    tex.magFilter = THREE.NearestFilter;
    tex.needsUpdate = true;
    const w = grid.nx * grid.cell;
    const h = grid.nz * grid.cell;
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false }),
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(grid.originX + w / 2, 0.03, grid.originZ + h / 2);
    mesh.renderOrder = 2;
    this.gridMesh = mesh;
    this.scene.add(mesh);
  }

  setGridVisible(visible: boolean) {
    if (this.gridMesh) this.gridMesh.visible = visible;
  }

  setMarkers(start: [number, number] | null, goal: [number, number] | null) {
    this.markerGroup.clear();
    const add = (p: [number, number], color: number) => {
      const pin = new THREE.Mesh(
        new THREE.ConeGeometry(0.12, 0.4, 16),
        new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.4 }),
      );
      pin.rotation.x = Math.PI;
      pin.position.set(p[0], 0.25, p[1]);
      this.markerGroup.add(pin);
    };
    if (start) add(start, 0x33dd77);
    if (goal) add(goal, 0xff4466);
  }

  setObstacles(obstacles: VirtualObstacle[]) {
    this.obstacleGroup.clear();
    for (const o of obstacles) {
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(o.w, o.h, o.d),
        new THREE.MeshStandardMaterial({ color: 0xa866ff, transparent: true, opacity: 0.75 }),
      );
      mesh.position.set(o.x, o.h / 2, o.z);
      mesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry), new THREE.LineBasicMaterial({ color: 0xe0ccff })));
      this.obstacleGroup.add(mesh);
    }
  }

  /**
   * 経路を表示し、ロボットを speed [m/s] で走らせる（到着後は少し待って繰り返す）。
   * reveal を渡すと網羅走行として、通ったところを床に塗っていき、走り終えたら取り残しを表示する
   */
  setPath(path: [number, number][] | null, speed: number, reveal: CoverageReveal | null = null) {
    if (this.pathLine) {
      this.scene.remove(this.pathLine);
      this.pathLine.geometry.dispose();
      (this.pathLine.material as THREE.Material).dispose();
      this.pathLine = null;
    }
    this.clearCoverage();
    this.robotAnim = null;
    this.robot.visible = false;
    if (!path || path.length < 2) return;
    const pts = path.map(([x, z]) => new THREE.Vector3(x, 0.06, z));
    this.pathLine = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0x40e0ff, transparent: true, opacity: reveal ? 0.45 : 1 }),
    );
    this.pathLine.renderOrder = 4;
    this.scene.add(this.pathLine);
    if (reveal && this.grid) this.createCoverage(this.grid, reveal);
    this.robotAnim = { points: pts, seg: 0, along: 0, travelled: 0, speed, pause: 0.6 };
    this.robot.visible = true;
    this.robot.position.set(pts[0].x, 0, pts[0].z);
  }

  /** ロボットの見た目の大きさを半径 [m] に合わせる */
  setRobotRadius(radius: number) {
    const s = radius / 0.25;
    this.robot.scale.set(s, 1, s);
  }

  setSimVisible(visible: boolean) {
    if (this.coverageMesh) this.coverageMesh.visible = visible;
    this.markerGroup.visible = visible;
    this.obstacleGroup.visible = visible;
    if (this.pathLine) this.pathLine.visible = visible;
    this.robot.visible = visible && this.robotAnim !== null;
  }

  // ---------- 内部処理 ----------

  private createCoverage(grid: OccupancyGrid, reveal: CoverageReveal) {
    const data = new Uint8Array(grid.nx * grid.nz * 4);
    const tex = new THREE.DataTexture(data, grid.nx, grid.nz, THREE.RGBAFormat);
    tex.magFilter = THREE.NearestFilter;
    tex.needsUpdate = true;
    const w = grid.nx * grid.cell;
    const h = grid.nz * grid.cell;
    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(w, h),
      new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false }),
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(grid.originX + w / 2, 0.035, grid.originZ + h / 2);
    mesh.renderOrder = 3;
    this.coverageMesh = mesh;
    this.reveal = { ...reveal, data, tex, next: 0, finished: false };
    this.scene.add(mesh);
  }

  private clearCoverage() {
    if (this.coverageMesh) {
      this.scene.remove(this.coverageMesh);
      this.coverageMesh.geometry.dispose();
      const mat = this.coverageMesh.material as THREE.MeshBasicMaterial;
      mat.map?.dispose();
      mat.dispose();
      this.coverageMesh = null;
    }
    this.reveal = null;
  }

  private paintCell(r: RevealState, k: number, rgba: number[]) {
    const grid = this.grid!;
    const cx = k % grid.nx;
    const cz = Math.floor(k / grid.nx);
    // setGrid と同じく、テクスチャの行は上下を反転して書く
    r.data.set(rgba, ((grid.nz - 1 - cz) * grid.nx + cx) * 4);
  }

  /** 走行距離 travelled までに掃除されたマスを塗る */
  private updateReveal(travelled: number) {
    const r = this.reveal;
    if (!r || !this.grid) return;
    const before = r.next;
    while (r.next < r.order.length && r.at[r.next] <= travelled) this.paintCell(r, r.order[r.next++], CLEANED_RGBA);
    if (r.next !== before) r.tex.needsUpdate = true;
  }

  private finishReveal() {
    const r = this.reveal;
    if (!r || r.finished) return;
    this.updateReveal(Infinity);
    for (const k of r.missed) this.paintCell(r, k, MISSED_RGBA);
    r.finished = true;
    r.tex.needsUpdate = true;
  }

  private resetReveal() {
    const r = this.reveal;
    if (!r) return;
    r.data.fill(0);
    r.next = 0;
    r.finished = false;
    r.tex.needsUpdate = true;
  }

  private createRobot() {
    const g = new THREE.Group();
    const body = new THREE.Mesh(
      new THREE.CylinderGeometry(0.25, 0.25, 0.28, 32),
      new THREE.MeshStandardMaterial({ color: 0xff8a2a, metalness: 0.2, roughness: 0.5 }),
    );
    body.position.y = 0.16;
    const sensor = new THREE.Mesh(
      new THREE.CylinderGeometry(0.07, 0.07, 0.08, 16),
      new THREE.MeshStandardMaterial({ color: 0x222222 }),
    );
    sensor.position.y = 0.34;
    const nose = new THREE.Mesh(new THREE.BoxGeometry(0.12, 0.06, 0.06), new THREE.MeshStandardMaterial({ color: 0xffffff }));
    nose.position.set(0.22, 0.22, 0);
    g.add(body, sensor, nose);
    return g;
  }

  private resize() {
    const w = this.container.clientWidth || 1;
    const h = this.container.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  private readonly handlePointerDown = (e: PointerEvent) => {
    this.downAt = { x: e.clientX, y: e.clientY };
  };

  private readonly handlePointerUp = (e: PointerEvent) => {
    const down = this.downAt;
    this.downAt = null;
    // ドラッグ（視点の回転）はクリックとみなさない
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 5 || this.clickTarget === "none") return;
    const rect = this.renderer.domElement.getBoundingClientRect();
    const ndc = new THREE.Vector2(((e.clientX - rect.left) / rect.width) * 2 - 1, -((e.clientY - rect.top) / rect.height) * 2 + 1);
    const ray = new THREE.Raycaster();
    ray.setFromCamera(ndc, this.camera);
    if (this.clickTarget === "plane") {
      const hit = ray.intersectObjects(Array.from(this.planeMeshes.values()), false)[0];
      this.onPlaneClick(hit ? (hit.object.userData.planeId as number) : null);
    } else {
      const p = new THREE.Vector3();
      if (ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), p)) this.onFloorClick(p.x, p.z);
    }
  };

  private readonly tick = (timestamp: number) => {
    this.timer.update(timestamp);
    const dt = Math.min(this.timer.getDelta(), 0.1);
    this.controls.update();

    if (this.scanAnim && this.points && this.cloud) {
      const t = (performance.now() - this.scanAnim.start) / this.scanAnim.duration;
      if (t >= 1) this.stopScan();
      else {
        const n = Math.max(1, Math.floor(t * this.cloud.count));
        this.points.geometry.setDrawRange(0, n);
        const i = n - 1;
        const sid = this.cloud.scanId ? this.cloud.scanId[i] : 0;
        const st = this.stations.find((s) => s.id === sid);
        const pos = this.beam.geometry.getAttribute("position") as THREE.BufferAttribute;
        if (st) pos.setXYZ(0, ...st.position);
        pos.setXYZ(1, this.cloud.positions[i * 3], this.cloud.positions[i * 3 + 1], this.cloud.positions[i * 3 + 2]);
        pos.needsUpdate = true;
        this.beam.visible = !!st;
      }
    }

    const anim = this.robotAnim;
    if (anim) {
      if (anim.pause > 0) anim.pause -= dt;
      else {
        anim.along += anim.speed * dt;
        anim.travelled += anim.speed * dt;
        while (anim.seg < anim.points.length - 1) {
          const len = anim.points[anim.seg].distanceTo(anim.points[anim.seg + 1]);
          if (anim.along < len) break;
          anim.along -= len;
          anim.seg++;
        }
        if (anim.seg >= anim.points.length - 1) {
          // ゴールに着いたらスタートに戻って繰り返す。網羅走行は取り残しを見せてから、掃除の跡を消してやり直す
          anim.seg = 0;
          anim.along = 0;
          anim.travelled = 0;
          anim.pause = this.reveal ? 4.0 : 1.0;
          this.finishReveal();
        } else if (this.reveal?.finished) this.resetReveal();
        this.updateReveal(anim.travelled);
        const a = anim.points[anim.seg];
        const b = anim.points[anim.seg + 1];
        const len = a.distanceTo(b) || 1;
        const p = a.clone().lerp(b, anim.along / len);
        this.robot.position.set(p.x, 0, p.z);
        this.robot.rotation.y = Math.atan2(-(b.z - a.z), b.x - a.x);
      }
    }

    this.renderer.render(this.scene, this.camera);
  };
}
