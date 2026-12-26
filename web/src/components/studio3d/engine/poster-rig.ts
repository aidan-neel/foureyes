import * as T from "three";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import type { StudioSceneState, StudioTelemetry } from "../studio-types";
import { createPaperMicroGrainPBR } from "./textures";

const up = new T.Vector3(0, 1, 0);
const sides = [-1, 1];
const planes = [
  new T.Vector4(0, 0, 1, 1),
  new T.Vector4(0, 0, -1, 1),
  new T.Vector4(1, 0, 0, 1),
  new T.Vector4(-1, 0, 0, 1),
  new T.Vector4(0, 1, 0, 1),
  new T.Vector4(0, -1, 0, 1),
];

function clip(points: T.Vector4[], plane: T.Vector4) {
  const result: T.Vector4[] = [];
  let a = points.at(-1);
  if (!a) return points;
  let da = a.dot(plane);
  for (const b of points) {
    const db = b.dot(plane);
    if (da < 0 !== db < 0) result.push(a.clone().lerp(b, da / (da - db)));
    if (db >= 0) result.push(b);
    a = b;
    da = db;
  }
  return result;
}

function contactShadow() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Unable to create contact shadows");
  const gradient = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  gradient.addColorStop(0, "#000b");
  gradient.addColorStop(1, "#0000");
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, 128, 128);
  return new T.CanvasTexture(canvas);
}

const finish = (color: number, metalness = 0, roughness = 0.6) =>
  new T.MeshStandardMaterial({ color, metalness, roughness });

export class PosterRig {
  readonly root = new T.Group();
  private readonly mount = new T.Group();
  private readonly panel = new T.Group();
  private readonly grain = createPaperMicroGrainPBR();
  private readonly paper = new T.MeshPhysicalMaterial({
    roughness: 0.88,
    sheen: 0.25,
    sheenRoughness: 0.85,
    sheenColor: 0xfff8eb,
    side: T.DoubleSide,
    normalMap: this.grain.normalMap,
    roughnessMap: this.grain.roughnessMap,
  });
  private readonly sheet = new T.PlaneGeometry(1, 1, 40, 40);
  private readonly projected = Array.from({ length: 41 * 41 }, () => new T.Vector4());
  private readonly shadow = contactShadow();
  private readonly calibrated = { value: false };
  private texture: T.Texture | null = null;
  private previous?: StudioSceneState;
  private loadId = 0;
  private floorY = 0;

  constructor(private readonly onLoad: (loading: boolean, error: string | null) => void) {
    const mesh = new T.Mesh(this.sheet, this.paper);
    mesh.castShadow = mesh.receiveShadow = true;
    this.root.add(this.panel, this.mount);
    this.panel.add(mesh);
    this.paper.onBeforeCompile = (shader) => {
      shader.uniforms.printed = this.calibrated;
      shader.fragmentShader =
        "uniform bool printed;\n" +
        shader.fragmentShader.replace(
          "#include <map_fragment>",
          `#include <map_fragment>
        if (printed) {
          vec3 ink = sRGBTransferOETF(diffuseColor).rgb;
          ink = 0.04 + vec3(0.90,0.891,0.872) * (ink + 0.055*ink*(1.0-ink)*(2.0*ink-1.0));
          diffuseColor = sRGBTransferEOTF(vec4(ink,1.0));
        }`,
        );
    };
  }

  apply(state: StudioSceneState, position: T.Vector3, yawDeg: number, floorY: number) {
    const old = this.previous;
    this.previous = state;
    this.root.position.copy(position);
    this.root.rotation.y = T.MathUtils.degToRad(yawDeg);
    this.panel.rotation.x = -T.MathUtils.degToRad(state.tiltDeg);
    const floor = floorY - position.y;
    const url = state.surfaceMode === "gray_control" ? null : state.patchImageUrl;
    const lastUrl = old?.surfaceMode === "gray_control" ? null : old?.patchImageUrl;
    if (lastUrl !== url) this.load(url);
    this.surface();
    if (
      old?.physicalSideCm === state.physicalSideCm &&
      old.mountId === state.mountId &&
      old.bowCm === state.bowCm &&
      old.tiltDeg === state.tiltDeg &&
      this.floorY === floor
    )
      return;
    this.floorY = floor;
    const side = state.physicalSideCm / 100;
    const bow = state.bowCm / 100;
    const banner = state.mountId === "hanging_banner";
    const pos = this.sheet.getAttribute("position");
    const uv = this.sheet.getAttribute("uv");
    for (let i = 0; i < pos.count; i++) {
      const x = uv.getX(i) * 2 - 1,
        y = uv.getY(i) * 2 - 1;
      const sag = Math.sin(Math.PI * uv.getY(i));
      const ripple = 0.0015 * Math.sin(5.1 * x + 1.3 * y + 0.7);
      let z = bow * (1 - x * x) + ripple;
      let height = (y * side) / 2;
      if (state.mountId === "wall_poster") z *= 1 - y * y;
      if (banner) {
        z *= sag * (0.72 + 0.28 * Math.cos(uv.getX(i) * 6 * Math.PI));
        height -= bow * (Math.cosh(1) - Math.cosh(x)) * sag;
      }
      pos.setXYZ(i, (x * side) / 2, height, z);
    }
    pos.needsUpdate = true;
    this.sheet.computeVertexNormals();
    this.sheet.computeBoundingSphere();
    this.rebuild(state.mountId, side, bow);
  }

  private surface() {
    const mode = this.previous?.surfaceMode;
    const map = mode === "gray_control" ? null : this.texture;
    this.calibrated.value = mode === "printed" && !!map;
    this.paper.color.setHex(map ? 0xffffff : 0x808080);
    if (this.paper.map === map) return;
    this.paper.map = map;
    this.paper.needsUpdate = true;
  }

  private load(url: string | null) {
    const id = ++this.loadId;
    this.texture?.dispose();
    this.texture = null;
    this.onLoad(!!url, null);
    if (!url) return;
    new T.TextureLoader().load(
      url,
      (texture) => {
        if (id !== this.loadId) return texture.dispose();
        texture.colorSpace = T.SRGBColorSpace;
        texture.anisotropy = 8;
        this.texture = texture;
        this.surface();
        this.onLoad(false, null);
      },
      undefined,
      () => {
        if (id === this.loadId) this.onLoad(false, "Could not load the poster image");
      },
    );
  }

  private clearMount() {
    const materials = new Set<T.Material>();
    this.mount.traverse((obj) => {
      if (!(obj instanceof T.Mesh)) return;
      obj.geometry.dispose();
      materials.add(obj.material);
    });
    for (const material of materials) material.dispose();
    this.mount.clear();
  }

  private rebuild(kind: StudioSceneState["mountId"], s: number, bow: number) {
    this.clearMount();
    const face = new T.Group();
    face.rotation.copy(this.panel.rotation);
    this.mount.add(face);
    const dark = finish(0x25272a, 0.18);
    const metal = finish(0xadb4b8, 0.84, 0.31);
    const box = (
      m: T.Material,
      x: number,
      y: number,
      z: number,
      w: number,
      h: number,
      d: number,
      r = 0,
    ) => {
      const geo = r ? new RoundedBoxGeometry(w, h, d, 2, r) : new T.BoxGeometry(w, h, d);
      const mesh = new T.Mesh(geo, m);
      mesh.position.set(x, y, z);
      mesh.castShadow = mesh.receiveShadow = true;
      face.add(mesh);
      return mesh;
    };
    const strut = (m: T.Material, start: T.Vector3, end: T.Vector3, r: number) => {
      const a = start.applyEuler(face.rotation);
      const tube = new T.Mesh(new T.CylinderGeometry(r, r, a.distanceTo(end), 12), m);
      tube.position.lerpVectors(a, end, 0.5);
      tube.quaternion.setFromUnitVectors(up, end.clone().sub(a).normalize());
      tube.castShadow = tube.receiveShadow = true;
      this.mount.add(tube);
    };
    const half = s / 2;
    if (kind === "hanging_banner") {
      for (const sign of sides) {
        box(metal, 0, sign * half, 0, s + 0.054, 0.027, 0.023, 0.005);
        box(dark, 0, sign * half, 0.012, s + 0.04, 0.004, 0.002);
        const x = sign * 0.39 * s;
        strut(metal, new T.Vector3(x, half, 0), new T.Vector3(x, 3.5, 0), 0.002);
      }
      return;
    }
    if (kind === "wall_poster") {
      box(dark, 0, 0, -0.024, s + 0.076, s + 0.076, 0.042);
      const tape = new T.MeshStandardMaterial({
        color: 0xf4d9a0,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
      });
      for (const a of sides)
        for (const b of sides) {
          const x = half - Math.min(s * 0.09, 0.022);
          const strip = box(
            tape,
            a * x,
            b * x,
            bow * (1 - (x / half) ** 2) ** 2 + 0.002,
            Math.min(0.116, s * 0.54),
            0.024,
            0.0006,
          );
          strip.rotation.z = -a * b * 0.77;
        }
      return;
    }
    if (kind === "transit_lightbox") {
      const depth = bow + 0.04;
      const led = new T.MeshStandardMaterial({ emissive: 0xffe1ba, emissiveIntensity: 3 });
      box(dark, 0, 0, -0.046, s + 0.119, s + 0.119, 0.078, 0.013);
      for (const sign of sides) {
        const p = sign * (half + 0.035);
        box(metal, p, 0, depth / 2 - 0.01, 0.05, s + 0.12, depth + 0.024, 0.006);
        box(metal, 0, p, depth / 2 - 0.01, s + 0.02, 0.05, depth + 0.024, 0.006);
        box(led, sign * (half + 0.006), 0, bow + 0.004, 0.008, s + 0.012, 0.006);
        box(led, 0, sign * (half + 0.006), bow + 0.004, s, 0.008, 0.006);
        const x = sign * s * 0.34;
        strut(metal, new T.Vector3(x, 0, -0.11), new T.Vector3(x, this.floorY, -0.11), 0.036);
      }
      const glass = new T.MeshPhysicalMaterial({
        transmission: 0.92,
        roughness: 0.06,
        ior: 1.5,
        specularIntensity: 0.9,
        clearcoat: 1,
        thickness: 0.005,
      });
      box(glass, 0, 0, bow + 0.022, s + 0.019, s + 0.019, 0.005).castShadow = false;
      return;
    }
    box(dark, 0, 0, -0.016, s + 0.044, s + 0.044, 0.024, 0.005);
    const wood = finish(0x966644);
    const contact = new T.MeshBasicMaterial({
      map: this.shadow,
      transparent: true,
      depthWrite: false,
    });
    for (const sign of sides) {
      const p = sign * (half + 0.016);
      box(metal, p, 0, -0.006, 0.012, s + 0.044, 0.019, 0.003);
      box(metal, 0, p, -0.006, s + 0.02, 0.012, 0.019, 0.003);
      const foot = new T.Vector3(
        sign * s * 0.41,
        this.floorY,
        half * Math.sin(-face.rotation.x) + 0.025,
      );
      strut(wood, new T.Vector3(sign * s * 0.3, 0, -0.046), foot, 0.019);
      const shade = new T.Mesh(new T.PlaneGeometry(0.24, 0.32), contact);
      shade.rotation.x = -Math.PI / 2;
      shade.position.copy(foot).y += 0.002;
      this.mount.add(shade);
    }
    strut(
      wood,
      new T.Vector3(0, s * 0.28, -0.05),
      new T.Vector3(0, this.floorY, -0.36 - s * 0.22),
      0.022,
    );
  }

  projectScreenBox(
    camera: T.Camera,
    width: number,
    height: number,
  ): Pick<StudioTelemetry, "posterScreenBox" | "posterCoveragePct"> {
    const empty = { posterScreenBox: null, posterCoveragePct: 0 };
    const idx = this.sheet.index;
    if (!idx || width <= 0 || height <= 0) return empty;
    camera.updateMatrixWorld();
    this.panel.updateWorldMatrix(true, false);
    const clipMatrix = new T.Matrix4()
      .multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse)
      .multiply(this.panel.matrixWorld);
    const pos = this.sheet.getAttribute("position");
    for (const [i, p] of this.projected.entries()) {
      p.set(pos.getX(i), pos.getY(i), pos.getZ(i), 1).applyMatrix4(clipMatrix);
    }
    let left = 1,
      top = 1,
      right = 0,
      bottom = 0,
      area = 0;
    // Clip actual triangles before dividing by w, including when walking through the sheet.
    for (let i = 0; i < idx.count; i += 3) {
      const a = this.projected[idx.getX(i)],
        b = this.projected[idx.getX(i + 1)],
        c = this.projected[idx.getX(i + 2)];
      if (!a || !b || !c) continue;
      let poly = [a, b, c];
      for (const plane of planes) {
        if (poly.some((p) => p.dot(plane) < 0)) poly = clip(poly, plane);
        if (!poly.length) break;
      }
      const last = poly.at(-1);
      if (!last) continue;
      let u = last.x / last.w,
        v = last.y / last.w,
        sum = 0;
      for (const p of poly) {
        const x = p.x / p.w,
          y = p.y / p.w;
        left = Math.min(left, (1 + x) / 2);
        top = Math.min(top, (1 - y) / 2);
        right = Math.max(right, (1 + x) / 2);
        bottom = Math.max(bottom, (1 - y) / 2);
        sum += u * y - v * x;
        u = x;
        v = y;
      }
      area += Math.abs(sum) / 8;
    }
    return area > 0
      ? {
          posterScreenBox: [
            Math.max(0, left),
            Math.max(0, top),
            Math.min(1, right),
            Math.min(1, bottom),
          ],
          posterCoveragePct: Math.min(100, area * 100),
        }
      : empty;
  }

  dispose() {
    this.loadId++;
    this.root.removeFromParent();
    this.clearMount();
    this.shadow.dispose();
    this.sheet.dispose();
    this.paper.dispose();
    this.texture?.dispose();
    this.grain.dispose();
  }
}
