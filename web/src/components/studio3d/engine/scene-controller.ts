import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { EXRLoader } from "three/addons/loaders/EXRLoader.js";
import { Sky } from "three/addons/objects/Sky.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import type {
  StudioCameraPose,
  StudioCatalog,
  StudioQualityTier,
} from "../../../api/studio3d-schema";
import type {
  StudioEngineHandle,
  StudioLoadState,
  StudioSceneState,
  StudioTelemetry,
} from "../studio-types";
import { PosterRig } from "./poster-rig";
import { GTAOPass } from "./textures";
import { DEFAULT_WORLDS, WorldBuilder } from "./worlds";

type Callbacks = {
  onTelemetry: (value: StudioTelemetry) => void;
  onLoadState: (value: StudioLoadState) => void;
};

const { clamp, degToRad, radToDeg, lerp } = T.MathUtils;
function sunlight(k: number) {
  const t = clamp(k / 100, 22, 100);
  const r = t <= 66 ? 255 : 329.7 * (t - 60) ** -0.133;
  const g = t <= 66 ? 99.47 * Math.log(t) - 161.12 : 288.12 * (t - 60) ** -0.0755;
  const b = t >= 66 ? 255 : 138.52 * Math.log(t - 10) - 305.04;
  return new T.Color().setRGB(
    clamp(r / 255, 0, 1),
    clamp(g / 255, 0, 1),
    clamp(b / 255, 0, 1),
    T.SRGBColorSpace,
  );
}

function atmosphere(renderer: T.WebGLRenderer, scene: T.Scene, catalog: StudioCatalog | null) {
  const room = new RoomEnvironment();
  const pmrem = new T.PMREMGenerator(renderer);
  let environment = pmrem.fromScene(room, 0.04);
  room.dispose();
  scene.environment = environment.texture;
  let disposed = false;
  const sky = new Sky();
  sky.scale.setScalar(400);
  const sun = new T.DirectionalLight();
  const spot = new T.SpotLight(0xffffff, 0, 14, 0.42, 0.55, 1.5);
  const fill = new T.HemisphereLight(0xe3edff, 0xcbbda8);
  for (const l of [sun, spot]) {
    l.castShadow = true;
    l.shadow.mapSize.set(2048, 2048);
    l.shadow.bias = -0.00012;
    l.shadow.normalBias = 0.005;
  }
  Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 0.25, far: 42 });
  sun.shadow.camera.updateProjectionMatrix();
  sun.shadow.radius = 1.6;
  scene.add(sky, sun, sun.target, spot, spot.target, fill);
  if (catalog?.assets.hdri_available !== false) {
    new EXRLoader().setDataType(T.FloatType).load(
      catalog?.assets.hdri_exr_url || "/api/studio3d/assets/goegap.exr",
      (texture) => {
        if (disposed) return texture.dispose();
        try {
          // The HDR sun reaches 313,344. The directional light already supplies direct sunlight.
          const pixels = texture.image.data;
          if (pixels instanceof Float32Array) {
            for (let i = 0; i < pixels.length; i++) if ((pixels[i] ?? 0) > 64) pixels[i] = 64;
          }
          const next = pmrem.fromEquirectangular(texture);
          scene.environment = next.texture;
          environment.dispose();
          environment = next;
        } finally {
          texture.dispose();
        }
      },
      undefined,
      () => {
        /* RoomEnvironment remains active if the EXR is unavailable. */
      },
    );
  }

  return {
    sky,
    update(state: StudioSceneState, center: T.Vector3) {
      const overcast = state.lightingId === "overcast",
        dusk = state.lightingId === "dusk_streetlamp",
        torch = state.lightingId === "flashlight_dark",
        dark = torch || state.lightingId === "night_alley" || state.lightingId === "dark_room";
      const ambient =
        catalog?.lighting.find((p) => p.id === state.lightingId)?.ambient_intensity ??
        (dark ? 0.04 : 0.9);
      const dir = new T.Vector3().setFromSphericalCoords(
        1,
        degToRad(90 - state.sunElevationDeg),
        degToRad(state.sunAzimuthDeg),
      );
      const color = sunlight(state.kelvin);
      sun.position.copy(center).addScaledVector(dir, 18);
      sun.target.position.copy(center);
      sun.color.copy(color);
      sun.intensity = torch ? 0 : state.sunIntensity;
      spot.position.copy(center).addScaledVector(dir, 2.8);
      spot.target.position.copy(center);
      spot.color.copy(color);
      spot.intensity = torch ? state.sunIntensity * 14 : 0;
      fill.intensity = ambient * (dark ? 0.35 : 0.59);
      scene.environmentIntensity = ambient * (dark ? 0.45 : 0.85);
      sky.visible = !dark;
      scene.background = dark
        ? new T.Color(state.lightingId === "night_alley" ? 0x060a14 : 0x040507)
        : null;
      const u = sky.material.uniforms;
      for (const [key, value] of Object.entries({
        sunPosition: dir,
        mieColor: sun.color,
        rayleigh: dusk ? 2.7 : overcast ? 0.42 : 1.36,
        mieCoefficient: overcast ? 0.033 : 0.006,
        cloudCoverage: overcast ? 0.94 : 0.32,
        cloudDensity: overcast ? 0.9 : 0.43,
        showSunDisc: overcast ? 0 : 1,
      })) {
        if (u[key]) u[key].value = value;
      }
    },
    dispose() {
      disposed = true;
      scene.environment = null;
      environment.dispose();
      pmrem.dispose();
      sun.dispose();
      spot.dispose();
      fill.dispose();
      sky.dispose();
    },
  };
}

function pipeline(
  renderer: T.WebGLRenderer,
  scene: T.Scene,
  camera: T.PerspectiveCamera,
  tier: StudioQualityTier,
) {
  if (tier === "fast") return null;
  const ultra = tier === "ultra";
  const target = new T.WebGLRenderTarget(1, 1, {
    type: T.HalfFloatType,
    samples: Math.min(4, renderer.capabilities.maxSamples),
    depthTexture: ultra ? new T.DepthTexture(1, 1) : null,
  });
  const composer = new EffectComposer(renderer, target);
  composer.addPass(new RenderPass(scene, camera));
  if (ultra) composer.addPass(new GTAOPass(camera));
  composer.addPass(new UnrealBloomPass(new T.Vector2(1, 1), 0.105, 0.31, 1.14));
  composer.addPass(new OutputPass());
  return composer;
}

function navigation(canvas: HTMLCanvasElement, camera: T.PerspectiveCamera, poster: T.Vector3) {
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.105;
  controls.enablePan = false;
  controls.minDistance = 0.08;
  controls.autoRotateSpeed = 0.72;
  const abort = new AbortController();
  const options = { signal: abort.signal };
  const keys = new Set<string>();
  const velocity = new T.Vector3();
  const move = new T.Vector3();
  const angles = new T.Euler(0, 0, 0, "YXZ");
  const target = controls.target;
  let drag: number | null = null;
  let aperture = 0.009;
  let flight: ((dt: number) => boolean) | null = null;
  const stop = () => {
    keys.clear();
    velocity.setScalar(0);
    if (drag !== null && canvas.hasPointerCapture(drag)) canvas.releasePointerCapture(drag);
    drag = null;
  };
  canvas.tabIndex = 0;
  canvas.setAttribute("aria-label", "3D studio viewport");
  canvas.addEventListener(
    "pointerdown",
    (e) => {
      canvas.focus({ preventScroll: true });
      flight = null;
      if (controls.enabled || drag !== null) return;
      drag = e.pointerId;
      canvas.setPointerCapture(drag);
      angles.setFromQuaternion(camera.quaternion, "YXZ");
    },
    options,
  );
  canvas.addEventListener(
    "pointermove",
    (e) => {
      if (e.pointerId !== drag) return;
      angles.y -= e.movementX * 0.003;
      angles.x = clamp(angles.x - e.movementY * 0.003, -1.55, 1.55);
      camera.quaternion.setFromEuler(angles);
      camera.getWorldDirection(target).add(camera.position);
    },
    options,
  );
  canvas.addEventListener(
    "lostpointercapture",
    () => {
      drag = null;
    },
    options,
  );
  canvas.addEventListener(
    "keydown",
    (e) => {
      if (
        controls.enabled ||
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        !/^Key[WASDQE]$|^Shift(Left|Right)$/.test(e.code)
      )
        return;
      e.preventDefault();
      flight = null;
      keys.add(e.code);
    },
    options,
  );
  canvas.addEventListener("keyup", (e) => keys.delete(e.code), options);
  canvas.addEventListener("blur", stop, options);
  window.addEventListener("blur", stop, options);
  controls.addEventListener("start", () => {
    flight = null;
  });

  const pose = (): StudioCameraPose => ({
    position: camera.position.toArray(),
    target: target.toArray(),
    up: camera.up.toArray(),
    vfov_deg: camera.fov,
    aperture_radius: aperture,
    focus_distance: clamp(camera.position.distanceTo(poster), 0.4, 30),
  });
  function teleport(p: StudioCameraPose, animate = true) {
    stop();
    controls.autoRotate = false;
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = true;
    const from = camera.position.clone(),
      to = new T.Vector3(...p.position);
    const first = target.clone(),
      last = new T.Vector3(...p.target);
    const up = camera.up.clone(),
      end = new T.Vector3(...p.up).normalize();
    const fov = camera.fov;
    aperture = p.aperture_radius;
    let elapsed = 0;
    const step = (dt: number) => {
      elapsed += dt;
      const t = T.MathUtils.smootherstep(elapsed, 0, 0.56);
      camera.position.lerpVectors(from, to, t);
      camera.up.lerpVectors(up, end, t).normalize();
      target.lerpVectors(first, last, t);
      camera.lookAt(target);
      camera.fov = lerp(fov, p.vfov_deg, t);
      camera.updateProjectionMatrix();
      return t === 1;
    };
    flight =
      animate && !window.matchMedia("(prefers-reduced-motion: reduce)").matches ? step : null;
    if (!flight) step(1);
  }
  const axis = (a: string, b: string) => Number(keys.has(a)) - Number(keys.has(b));
  return {
    pose,
    teleport,
    mode(orbit: boolean) {
      stop();
      controls.enabled = orbit;
      canvas.style.cursor = orbit ? "grab" : "crosshair";
      if (orbit) target.copy(poster);
      else canvas.focus({ preventScroll: true });
    },
    update(dt: number, turntable: boolean) {
      if (flight) {
        if (flight(dt)) flight = null;
        return;
      }
      if (controls.enabled) {
        controls.autoRotate = turntable;
        controls.update(dt);
        return;
      }
      move.set(axis("KeyD", "KeyA"), 0, axis("KeyS", "KeyW")).applyQuaternion(camera.quaternion);
      move.y += axis("KeyE", "KeyQ");
      move.normalize().multiplyScalar(keys.has("ShiftLeft") || keys.has("ShiftRight") ? 6 : 1.9);
      velocity.lerp(move, 1 - Math.exp(-12 * dt));
      camera.position.addScaledVector(velocity, dt);
      target.addScaledVector(velocity, dt);
    },
    dispose() {
      stop();
      abort.abort();
      controls.dispose();
    },
  };
}

export function createStudioEngine(
  container: HTMLElement,
  catalog: StudioCatalog | null,
  callbacks: Callbacks,
): StudioEngineHandle {
  const renderer = new T.WebGLRenderer({
    antialias: true,
    powerPreference: "high-performance",
    preserveDrawingBuffer: true,
  });
  renderer.toneMapping = T.ACESFilmicToneMapping;
  renderer.outputColorSpace = T.SRGBColorSpace;
  renderer.shadowMap.enabled = true;
  // PCFSoftShadowMap was folded into PCFShadowMap in r188.
  renderer.shadowMap.type = T.PCFShadowMap;
  const canvas = renderer.domElement;
  Object.assign(canvas.style, { width: "100%", height: "100%", display: "block" });
  container.appendChild(canvas);
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(36, 1, 0.02, 600);
  camera.position.set(0, 1.5, 3);
  let mapState: StudioLoadState = { loading: false, label: "Ready", error: null, progress: 1 };
  let patchState: StudioLoadState | null = null;
  const report = (value: StudioLoadState) => {
    mapState = value;
    callbacks.onLoadState(value.loading || value.error ? value : (patchState ?? value));
  };
  const rig = new PosterRig((loading, error) => {
    patchState = loading || error ? { loading, label: "Poster", error, progress: null } : null;
    report(mapState);
  });
  scene.add(rig.root);
  const center = rig.root.position;
  const nav = navigation(canvas, camera, center);
  const worlds = new WorldBuilder(scene, report, catalog?.assets.dust2_glb_url);
  const light = atmosphere(renderer, scene, catalog);
  let composer: EffectComposer | null = null;
  let state: StudioSceneState | undefined;
  let disposed = false;
  let width = 1,
    height = 1;
  let home = nav.pose();
  const resize = (w: number, h: number) => {
    if (disposed || w <= 0 || h <= 0) return;
    width = Math.max(1, Math.round(w));
    height = Math.max(1, Math.round(h));
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height, false);
    composer?.setSize(width, height);
  };
  const observer = new ResizeObserver((entries) => {
    const rect = entries[0]?.contentRect;
    if (rect) resize(rect.width, rect.height);
  });
  observer.observe(container);
  resize(container.clientWidth, container.clientHeight);

  function clearPipeline() {
    for (const pass of composer?.passes ?? []) pass.dispose();
    composer?.dispose();
    composer = null;
  }
  function applyState(next: StudioSceneState) {
    if (disposed) return;
    const preset =
      catalog?.worlds.find((w) => w.id === next.worldId) ??
      DEFAULT_WORLDS.find((w) => w.id === next.worldId);
    if (!preset) throw new Error("Unknown studio world");
    const previous = state;
    state = next;
    if (previous?.quality !== next.quality) {
      clearPipeline();
      const scale = next.quality === "ultra" ? 2 : next.quality === "balanced" ? 1.5 : 1;
      renderer.setPixelRatio(Math.min(devicePixelRatio, scale));
      renderer.shadowMap.enabled = next.quality !== "fast";
      composer = pipeline(renderer, scene, camera, next.quality);
      resize(width, height);
    }
    renderer.toneMappingExposure = next.exposure;
    worlds.show(next.worldId);
    worlds.fitGalleryWall(next);
    const anchor = new T.Vector3(...preset.poster_position);
    rig.apply(
      next,
      anchor,
      preset.poster_facing_yaw_deg,
      preset.group === "dust2" ? anchor.y - 1.25 : 0,
    );
    light.update(next, center);
    if (previous?.cameraMode !== next.cameraMode) nav.mode(next.cameraMode === "orbit");
    if (previous?.worldId !== next.worldId) {
      home = preset.default_camera;
      nav.teleport(home, !!previous);
    }
  }
  const render = () => {
    light.sky.position.copy(camera.position);
    if (composer) composer.render();
    else renderer.render(scene, camera);
  };
  let last = performance.now();
  let start = last;
  let frames = 0;
  const delta = new T.Vector3();
  const frame = (now: number) => {
    if (disposed) return;
    const dt = clamp((now - last) / 1000, 0, 0.1);
    last = now;
    if (!state) return;
    nav.update(dt, state.turntable);
    render();
    if (++frames && now - start < 1000 / 6) return;
    delta.subVectors(camera.position, center);
    callbacks.onTelemetry({
      distanceM: delta.length(),
      azimuthDeg: radToDeg(Math.atan2(delta.x, delta.z)),
      elevationDeg: radToDeg(Math.atan2(delta.y, Math.hypot(delta.x, delta.z))),
      vfovDeg: camera.fov,
      fps: (frames * 1000) / (now - start),
      cameraPose: nav.pose(),
      ...rig.projectScreenBox(camera, width, height),
    });
    start = now;
    frames = 0;
  };
  renderer.setAnimationLoop(frame);

  async function captureFrameBlob(maxDim = 1280, quality = 0.94): Promise<Blob> {
    if (disposed || !state) throw new Error("Studio is not active");
    if (mapState.loading || patchState || mapState.error)
      throw new Error(mapState.error ?? patchState?.error ?? "Studio assets are loading");
    if (!Number.isFinite(maxDim) || maxDim < 1 || !Number.isFinite(quality))
      throw new Error("Invalid JPEG capture parameters");
    render();
    const scale = Math.min(1, maxDim / Math.max(canvas.width, canvas.height));
    let output = canvas;
    if (scale < 1) {
      output = document.createElement("canvas");
      output.width = Math.max(1, Math.round(canvas.width * scale));
      output.height = Math.max(1, Math.round(canvas.height * scale));
      const context = output.getContext("2d");
      if (!context) throw new Error("Unable to create capture canvas");
      context.imageSmoothingQuality = "high";
      context.drawImage(canvas, 0, 0, output.width, output.height);
    }
    return new Promise((resolve, reject) =>
      output.toBlob(
        (blob) => (blob ? resolve(blob) : reject(new Error("JPEG encoding failed"))),
        "image/jpeg",
        clamp(quality, 0, 1),
      ),
    );
  }

  return {
    applyState,
    resize,
    captureFrameBlob,
    getCameraPose: nav.pose,
    setCameraPose: nav.teleport,
    resetCamera: () => nav.teleport(home),
    dispose() {
      if (disposed) return;
      disposed = true;
      renderer.setAnimationLoop(null);
      observer.disconnect();
      nav.dispose();
      clearPipeline();
      worlds.dispose();
      rig.dispose();
      light.dispose();
      scene.clear();
      renderer.dispose();
      renderer.forceContextLoss();
      canvas.remove();
    },
  };
}
