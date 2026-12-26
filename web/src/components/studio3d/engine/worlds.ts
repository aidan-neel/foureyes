import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import type { StudioWorldId, StudioWorldPreset } from "../../../api/studio3d-schema";
import type { StudioLoadState, StudioSceneState } from "../studio-types";
import {
  createBrickPBR,
  createConcretePBR,
  createCorrugatedSteelPBR,
  createOakSlatsPBR,
  createPaverPBR,
  createTerrazzoFloorPBR,
  type PBRMaps,
} from "./textures";

type Point = [number, number, number];
function world(
  id: StudioWorldId,
  label: string,
  target: Point,
  yaw: number,
  distance: number,
  elevation: number,
  mount: StudioWorldPreset["default_mount"] = "easel_board",
  lighting: StudioWorldPreset["default_lighting"] = "golden_hour",
  description = `Open sightline at ${label.split(" · ")[1]}.`,
): StudioWorldPreset {
  const dust = id.startsWith("dust2");
  const center = new T.Vector3(...target);
  if (dust) center.y += 1.25;
  const offset = new T.Vector3().setFromSphericalCoords(
    distance,
    T.MathUtils.degToRad(90 - elevation),
    T.MathUtils.degToRad(yaw),
  );
  return {
    id,
    label,
    description,
    group: dust ? "dust2" : "architectural",
    poster_position: center.toArray(),
    poster_facing_yaw_deg: yaw,
    default_mount: mount,
    default_lighting: lighting,
    default_camera: {
      position: offset.add(center).toArray(),
      target: center.toArray(),
      up: [0, 1, 0],
      vfov_deg: 36,
      aperture_radius: 0.009,
      focus_distance: distance,
    },
  };
}

export const DEFAULT_WORLDS: StudioWorldPreset[] = [
  world("dust2_a_site", "Dust II · A-Site", [0, 0, 0.5], 0, 3.6, 5),
  world("dust2_a_long", "Dust II · A-Long", [-34, 0, -9.5], -90, 3.8, 5),
  world("dust2_catwalk", "Dust II · Catwalk", [-10.5, 2.5, 8.5], 90, 3.7, 4),
  world("dust2_ramp", "Dust II · A-Ramp", [12.5, 0, 13.6], 0, 3.8, 5),
  world("dust2_goose", "Dust II · Goose", [11.5, 0, -8.5], -45, 3.8, 5),
  world(
    "urban_plaza",
    "Urban plaza",
    [0, 1.35, 0],
    0,
    3.3,
    5,
    "transit_lightbox",
    "golden_hour",
    "Brick arcade and concrete paving.",
  ),
  world(
    "gallery_hallway",
    "Gallery hallway",
    [0, 1.4, 0],
    0,
    3.1,
    3,
    "wall_poster",
    "gallery_spot",
    "Oak fins and polished terrazzo.",
  ),
  world(
    "tactical_warehouse",
    "Tactical warehouse",
    [0, 1.55, 0],
    0,
    3.8,
    2,
    "hanging_banner",
    "overcast",
    "Ribbed steel loading bay with stacked freight.",
  ),
];

function release(root: T.Group, loaded = false) {
  root.removeFromParent();
  const resources = new Set<T.BufferGeometry | T.Material | T.Texture>();
  root.traverse((obj) => {
    if (obj instanceof T.Light) obj.dispose();
    if (!(obj instanceof T.Mesh)) return;
    resources.add(obj.geometry);
    for (const m of Array.isArray(obj.material) ? obj.material : [obj.material]) {
      resources.add(m);
      if (loaded)
        for (const value of Object.values(m)) if (value instanceof T.Texture) resources.add(value);
    }
  });
  for (const resource of resources) {
    if (resource instanceof T.Texture && resource.image instanceof ImageBitmap)
      resource.image.close();
    resource.dispose();
  }
  root.clear();
}

const finish = (color: number, metalness = 0, roughness = 0.63) =>
  new T.MeshStandardMaterial({ color, metalness, roughness });
const glow = (emissive: number, emissiveIntensity: number) =>
  new T.MeshStandardMaterial({ emissive, emissiveIntensity });
const signs = [-1, 1];

class Architecture {
  readonly root = new T.Group();
  wall?: T.Mesh;
  readonly steel = finish(0x30383e, 0.72, 0.36);
  readonly alloy = finish(0xc2c8cc, 0.83, 0.27);
  private readonly leases: PBRMaps[] = [];
  private readonly batches = new Map<T.Material, T.BufferGeometry[]>();

  pbr(create: () => PBRMaps, metalness = 0) {
    const maps = create();
    this.leases.push(maps);
    return new T.MeshStandardMaterial({
      map: maps.albedo,
      normalMap: maps.normalMap,
      roughnessMap: maps.roughnessMap,
      metalness,
    });
  }

  add(geometry: T.BufferGeometry, m: T.Material, x: number, y: number, z: number) {
    const mesh = new T.Mesh(geometry, m);
    mesh.position.set(x, y, z);
    mesh.receiveShadow = mesh.castShadow = !m.transparent;
    this.root.add(mesh);
    return mesh;
  }

  box = (
    m: T.Material,
    x: number,
    y: number,
    z: number,
    w: number,
    h: number,
    d: number,
    rz = 0,
    ry = 0,
  ) => {
    const geo = new T.BoxGeometry(w, h, d);
    const uv = geo.getAttribute("uv");
    for (let i = 0; i < uv.count; i++) {
      uv.setXY(
        i,
        (uv.getX(i) * (i < 8 ? d : w)) / 2,
        (uv.getY(i) * (i >= 8 && i < 16 ? d : h)) / 2,
      );
    }
    geo.rotateZ(rz).rotateY(ry).translate(x, y, z);
    const list = this.batches.get(m) ?? [];
    list.push(geo);
    this.batches.set(m, list);
  };

  build(id: StudioWorldId) {
    if (id === "urban_plaza") plaza(this);
    else if (id === "gallery_hallway") gallery(this);
    else warehouse(this);
    for (const [m, geometries] of this.batches) {
      this.add(mergeGeometries(geometries), m, 0, 0, 0);
      for (const geo of geometries) geo.dispose();
    }
    this.batches.clear();
  }

  dispose() {
    release(this.root);
    for (const maps of this.leases) maps.dispose();
  }
}

function plaza(a: Architecture) {
  const { box, steel, alloy } = a;
  const stone = a.pbr(createConcretePBR),
    oak = finish(0x9a6740);
  const glazing = finish(0x405565, 0.65, 0.16);
  const glass = new T.MeshPhysicalMaterial({
    color: 0xabcad5,
    transparent: true,
    opacity: 0.36,
    roughness: 0.12,
    depthWrite: false,
  });
  const lens = glow(0xffca82, 4);
  box(a.pbr(createPaverPBR), 0, -0.1, 2, 32, 0.2, 32);
  box(a.pbr(createBrickPBR), 0, 3.5, -2.8, 18, 7, 0.28);
  box(stone, 0, 3.45, -2.08, 18, 0.23, 1.35);
  for (let i = -3; i <= 3; i++) {
    const x = 2.4 * i;
    box(stone, x, 1.7, -2.4, 0.32, 3.4, 0.62);
    for (const y of [1.7, 5.1]) {
      box(steel, x + 1.2, y, -2.61, 1.64, 2.15, 0.12);
      box(glazing, x + 1.2, y, -2.53, 1.48, 1.99, 0.08);
      box(alloy, x + 1.2, y, -2.48, 0.04, 2, 0.04);
      box(steel, x + 1.2, y + 0.47, -2.48, 1.5, 0.06, 0.04);
      box(stone, x + 1.2, y - 1.08, -2.51, 1.78, 0.09, 0.33);
    }
    box(steel, x, 3.24, -0.53, 0.085, 0.135, 3.38);
    box(glass, x + 1.2, 3.29, -0.53, 2.31, 0.042, 3.35);
  }
  box(steel, 0, 3.25, 1.16, 17, 0.16, 0.11);
  const greens = [finish(0x536c3f), finish(0x819351), finish(0x354f37)];
  for (const sign of signs) {
    const x = sign * 2.1;
    box(stone, x, 0.2, -0.9, 1.72, 0.4, 0.5);
    for (let i = 0; i < 6; i++) box(oak, x, 0.43, -1.12 + i * 0.09, 1.9, 0.06, 0.076);
    box(stone, x * 0.84, 0.32, 0.25, 0.84, 0.64, 0.8);
    box(steel, x * 0.84, 0.644, 0.25, 0.74, 0.02, 0.7);
    for (let i = 0; i < 19; i++) {
      const t = i * 2.4;
      const leaf = a.add(
        new T.IcosahedronGeometry(0.16, 0),
        greens[i % 3] ?? steel,
        x * 0.84 + 0.25 * Math.cos(t),
        0.8,
        0.25 + 0.22 * Math.sin(t),
      );
      leaf.scale.set(0.54, 1.4 + (i % 5) * 0.32, 0.7);
      leaf.rotation.set(Math.sin(t) * 0.76, t, 0.38);
    }
    for (const z of [1.7, 3.8, 5.9]) {
      a.add(new T.CylinderGeometry(0.067, 0.081, 0.86, 24), alloy, sign * 2.5, 0.43, z);
      a.add(new T.CylinderGeometry(0.073, 0.073, 0.056, 24), steel, sign * 2.5, 0.75, z);
    }
    for (let j = 0; j < 9; j++) {
      const h = 6 + ((j * 13) % 9);
      box(stone, sign * 13, h / 2, j * 3 - 10, 4, h, 2.9);
      for (let y = 1; y < h; y += 2.5) box(glazing, sign * 10.98, y, j * 3 - 10, 0.06, 1.3, 2.4);
    }
  }
  a.add(new T.CylinderGeometry(0.038, 0.072, 2.7, 20), steel, 1.27, 1.35, -0.35);
  a.add(new T.CylinderGeometry(0.18, 0.13, 0.38, 16), lens, 1.27, 2.84, -0.35);
  a.add(new T.CylinderGeometry(0.11, 0.23, 0.105, 16), steel, 1.27, 3.08, -0.35);
  const lamp = new T.PointLight(0xffb56b, 7, 6);
  lamp.position.set(1.22, 2.73, -0.09);
  a.root.add(lamp);
}

function gallery(a: Architecture) {
  const { box, steel, alloy } = a;
  const concrete = a.pbr(createConcretePBR),
    oak = a.pbr(createOakSlatsPBR);
  const lens = glow(0xffddab, 4.2);
  box(a.pbr(createTerrazzoFloorPBR), 0, -0.1, 3, 7, 0.2, 16);
  box(concrete, 0, 1.9, -0.64, 7, 3.8, 0.2);
  a.wall = a.add(new T.BoxGeometry(2.04, 3.8, 0.54), concrete, 0, 1.9, -0.31);
  box(finish(0xdedbd2), 0, 3.84, 4, 7, 0.15, 11);
  for (const sign of signs) {
    box(oak, sign * 3, 1.9, 4, 0.2, 3.8, 10);
    box(oak, sign * 2, 1.9, -0.43, 1.89, 3.8, 0.19);
    box(steel, sign * 1.04, 1.9, -0.36, 0.04, 3.8, 0.22);
    box(lens, sign * 1.08, 1.9, -0.324, 0.014, 3.79, 0.014);
    box(alloy, sign * 2.88, 0.075, 4, 0.08, 0.15, 10);
    box(steel, sign * 2.2, 3.6, 1, 0.012, 0.36, 0.012);
  }
  box(steel, 0, 3.43, 1, 5.5, 0.066, 0.07);
  for (const x of [-2.03, -0.62, 0.62, 2.03]) {
    const outer = Math.abs(x) > 1;
    const light = new T.SpotLight(0xffddb0, outer ? 24 : 10, 7, outer ? 0.41 : 0.51, 0.72);
    light.position.set(x, 3.08, 1);
    light.target.position.set(outer ? x : x * 0.44, outer ? 0 : 1.2, outer ? 1.6 : 0);
    a.root.add(light, light.target);
    box(steel, x, 3.31, 1, 0.042, 0.2, 0.042);
    const axis = light.target.position.clone().sub(light.position).normalize();
    const shell = a.add(new T.CylinderGeometry(0.073, 0.106, 0.24, 32), steel, x, 3.17, 1);
    shell.quaternion.setFromUnitVectors(new T.Vector3(0, -1, 0), axis);
    const disc = a.add(new T.CylinderGeometry(0.092, 0.092, 0.012, 32), lens, x, 3.17, 1);
    disc.position.addScaledVector(axis, 0.124);
    disc.quaternion.copy(shell.quaternion);
  }
}

function warehouse(a: Architecture) {
  const { box, steel, alloy } = a;
  const rib = a.pbr(createCorrugatedSteelPBR, 0.49);
  const oak = finish(0x936a48),
    pine = finish(0xb78151),
    yellow = finish(0xf8b02b);
  const lens = glow(0xd7edff, 1.85);
  const floor = a.pbr(createConcretePBR);
  floor.color.setHex(0xaaaeb1);
  box(floor, 0, -0.1, 3, 22, 0.2, 25);
  box(rib, 0, 3, -4.1, 20, 6, 0.2);
  box(steel, 0, 6.12, 3, 20, 0.2, 16);
  for (const x of [-6, -3, 0, 3, 6]) {
    box(steel, x, 3, -3.8, 0.085, 6, 0.28);
    for (const z of [-3.97, -3.65]) box(steel, x, 3, z, 0.31, 6, 0.05);
    box(steel, x, 5.88, 3, 0.24, 0.24, 14);
    box(yellow, x, 0.49, -3.61, 0.32, 0.98, 0.045);
  }
  for (const z of [-2, 3, 8]) {
    box(steel, 0, 5.17, z, 20, 0.14, 0.13);
    for (let i = -9; i <= 9; i++) box(steel, i, 5.57, z, 1.34, 0.074, 0.085, i % 2 ? 0.72 : -0.72);
    for (const x of [-3.5, 0, 3.5]) {
      box(alloy, x, 5.02, z, 1.5, 0.13, 0.34);
      box(lens, x, 4.95, z, 1.42, 0.03, 0.32);
    }
    const light = new T.PointLight(0xe0eeff, 21, 10);
    light.position.set(0, 4.78, z);
    a.root.add(light);
  }
  for (const sign of signs) {
    box(rib, sign * 9.8, 3, 3, 0.2, 6, 14);
    box(yellow, sign * 1.15, 0.003, 3, 0.07, 0.006, 7.8);
    for (let n = 0; n < 9; n++) {
      box(steel, sign * 1.36, 0.003, n * 0.46, 0.31, 0.005, 0.45);
      box(yellow, sign * 1.36, 0.007, n * 0.46, 0.37, 0.004, 0.19, 0, sign * 0.6);
    }
  }
  for (const [x, count] of [
    [-2.7, 2],
    [-1.5, 1],
    [1.65, 2],
    [2.9, 3],
  ] as const) {
    for (let i = 0; i < count; i++) {
      const y = i * 1.04 + 0.52;
      box(oak, x, y, -1.8, 1.1, 0.86, 1.1);
      for (let j = -3; j <= 3; j++) box(pine, x + j * 0.15, y, -1.241, 0.143, 0.79, 0.018);
      for (const sign of signs) {
        box(steel, x + sign * 0.39, y, -1.8, 0.05, 0.91, 1.15);
        box(pine, x, y + sign * 0.4, -1.21, 1.1, 0.1, 0.08);
      }
      box(oak, x, y, -1.19, 1.21, 0.094, 0.042, 0.62);
      for (const k of [-1, 0, 1]) box(oak, x + k * 0.45, y - 0.47, -1.8, 0.12, 0.1, 1.12);
      box(pine, x, y - 0.415, -1.8, 1.16, 0.04, 1.14);
    }
    box(yellow, x, 0.003, -0.95, 1.15, 0.006, 0.075);
  }
  const haze = new T.MeshBasicMaterial({
    color: 0xbfe2ff,
    transparent: true,
    opacity: 0.014,
    depthWrite: false,
    blending: T.AdditiveBlending,
  });
  for (let i = -3; i <= 3; i++) {
    const x = i * 2.7;
    box(lens, x, 4.14, -3.84, 2.42, 1.14, 0.03);
    for (const k of [-1, 0, 1]) box(steel, x + k * 0.62, 4.14, -3.8, 0.05, 1.16, 0.05);
    a.add(
      new T.CylinderGeometry(0.6, 1.24, 5.8, 12, 1, true),
      haze,
      x - 0.7,
      2.04,
      -1.91,
    ).rotation.set(-0.76, 0, -0.23);
  }
}

export class WorldBuilder {
  private dust?: T.Group;
  private pending = false;
  private active?: StudioWorldId;
  private disposed = false;
  private readonly rooms = new Map<StudioWorldId, Architecture>();

  constructor(
    private readonly scene: T.Scene,
    private readonly status: (s: StudioLoadState) => void,
    private readonly url = "/api/studio3d/assets/dust2.glb",
  ) {}

  fitGalleryWall(state: StudioSceneState) {
    if (state.worldId !== "gallery_hallway") return;
    const wall = this.rooms.get(state.worldId)?.wall;
    if (!wall) return;
    const lean =
      Math.abs(Math.sin(T.MathUtils.degToRad(state.tiltDeg))) * (state.physicalSideCm / 200 + 0.06);
    wall.position.z = state.mountId === "wall_poster" ? -0.315 - lean : -0.78;
  }

  show(id: StudioWorldId) {
    if (this.active === id) return;
    this.active = id;
    this.dust?.removeFromParent();
    for (const room of this.rooms.values()) room.root.removeFromParent();
    const ready = { loading: false, label: "Ready", progress: 1, error: null };
    if (!id.startsWith("dust2")) {
      let room = this.rooms.get(id);
      if (!room) {
        room = new Architecture();
        room.build(id);
        this.rooms.set(id, room);
      }
      this.scene.add(room.root);
      return this.status(ready);
    }
    if (this.dust) {
      this.scene.add(this.dust);
      return this.status(ready);
    }
    const current = () => !this.disposed && this.active?.startsWith("dust2");
    const progress = (value: number | null) => {
      if (current())
        this.status({ loading: true, label: "Loading Dust II", progress: value, error: null });
    };
    progress(null);
    if (this.pending) return;
    this.pending = true;
    new GLTFLoader().load(
      this.url,
      ({ scene }) => {
        this.pending = false;
        if (this.disposed) return release(scene, true);
        scene.traverse((obj) => {
          if (!(obj instanceof T.Mesh)) return;
          obj.receiveShadow = obj.castShadow = true;
          for (const m of Array.isArray(obj.material) ? obj.material : [obj.material]) {
            if (!(m instanceof T.MeshStandardMaterial)) continue;
            m.envMapIntensity = 0.72;
            m.roughness = T.MathUtils.clamp(m.roughness, 0.42, 0.94);
          }
        });
        this.dust = scene;
        if (current()) {
          this.scene.add(scene);
          this.status(ready);
        }
      },
      (e) => progress(e.total ? e.loaded / e.total : null),
      () => {
        this.pending = false;
        if (current())
          this.status({ ...ready, label: "Dust II", error: "Could not load the Dust II model" });
      },
    );
  }

  dispose() {
    this.disposed = true;
    if (this.dust) release(this.dust, true);
    for (const room of this.rooms.values()) room.dispose();
    this.rooms.clear();
  }
}
