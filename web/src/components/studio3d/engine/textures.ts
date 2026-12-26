import type { PerspectiveCamera, WebGLRenderer, WebGLRenderTarget } from "three";
import { CanvasTexture, RepeatWrapping, SRGBColorSpace } from "three";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";

const size = 1024;
const mask = size - 1;
const fract = (x: number) => x - Math.floor(x);
const edge = (v: number) => Math.abs(fract(v + 0.5) - 0.5);
const saturate = (v: number) => Math.min(1, Math.max(0, v));
const variation = (x: number, y: number) => fract(52.982 * fract(x * 0.06711 + y * 0.00584));

interface Sample {
  r: number;
  g: number;
  b: number;
  height: number;
  rough: number;
}
type Finish = (s: Sample, u: number, v: number, grain: number, cloud: number) => void;

function paint(s: Sample, color: number, light: number, height: number, rough: number) {
  s.r = (color >> 16) * light;
  s.g = ((color >> 8) & 255) * light;
  s.b = (color & 255) * light;
  s.height = height;
  s.rough = rough;
}

function canvas(data: ImageData) {
  const element = document.createElement("canvas");
  element.width = element.height = size;
  const context = element.getContext("2d");
  if (!context) throw new Error("Unable to allocate PBR canvas");
  context.putImageData(data, 0, 0);
  const texture = new CanvasTexture(element);
  texture.wrapS = texture.wrapT = RepeatWrapping;
  texture.anisotropy = 4;
  return texture;
}

function clouds() {
  const field = new Float32Array(size * size);
  for (const cells of [8, 32, 128, 256]) {
    const step = size / cells;
    for (let y = 0; y < size; y++) {
      const row = Math.floor(y / step);
      const next = (row + 1) % cells;
      const t = fract(y / step);
      const column = (x: number) => variation(x, row) * (1 - t) + variation(x, next) * t;
      for (let x = 0; x < cells; x++) {
        const a = column(x);
        const delta = column((x + 1) % cells) - a;
        for (let i = 0; i < step; i++) {
          const p = y * size + x * step + i;
          field[p] = (field[p] ?? 0) + (a + (delta * i) / step - 0.5) * 0.65;
        }
      }
    }
  }
  return field;
}

function generate(finish: Finish) {
  const color = new ImageData(size, size);
  const normal = new ImageData(size, size);
  const roughness = new ImageData(size, size);
  const height = new Float32Array(size * size);
  const field = clouds();
  const s: Sample = { r: 0, g: 0, b: 0, height: 0, rough: 0 };
  let seed = 113;
  for (let p = 0; p < height.length; p++) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    finish(
      s,
      (p & mask) / size,
      Math.floor(p / size) / size,
      seed / 4294967296 - 0.5,
      field[p] ?? 0,
    );
    height[p] = s.height;
    const i = 4 * p;
    color.data[i] = s.r;
    color.data[i + 1] = s.g;
    color.data[i + 2] = s.b;
    roughness.data[i] = roughness.data[i + 1] = roughness.data[i + 2] = 255 * s.rough;
    color.data[i + 3] = roughness.data[i + 3] = 255;
  }
  const at = (x: number, y: number) => height[(y & mask) * size + (x & mask)] ?? 0;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const dx = at(x - 1, y) - at(x + 1, y);
      const dy = at(x, y + 1) - at(x, y - 1);
      const scale = 127 / Math.sqrt(1 + dx * dx + dy * dy);
      const i = (y * size + x) * 4;
      normal.data[i] = 128 + dx * scale;
      normal.data[i + 1] = 128 + dy * scale;
      normal.data[i + 2] = 128 + scale;
      normal.data[i + 3] = 255;
    }
  }
  const albedo = canvas(color);
  albedo.colorSpace = SRGBColorSpace;
  return { albedo, normalMap: canvas(normal), roughnessMap: canvas(roughness) };
}

export type PBRMaps = ReturnType<typeof generate> & { dispose(): void };

// Each caller owns a lease. A second viewport can outlive the first one.
function cached(finish: Finish): () => PBRMaps {
  let maps: ReturnType<typeof generate> | undefined;
  let users = 0;
  return () => {
    maps ??= generate(finish);
    users++;
    let released = false;
    return {
      ...maps,
      dispose() {
        if (released) return;
        released = true;
        if (--users || !maps) return;
        for (const map of Object.values(maps)) map.dispose();
        maps = undefined;
      },
    };
  };
}

export const createConcretePBR = cached((s, u, v, n, c) => {
  const joint = saturate(1 - 72 * edge(v * 8));
  const tie = saturate(3 - 99 * Math.hypot(edge(u * 4 + 0.5), edge(v * 4 + 0.5)));
  const pit = n > 0.488 ? 0.32 : 0;
  const board = variation(7, Math.floor(v * 8)) * 0.06;
  paint(
    s,
    0xbcb6aa,
    0.97 + board + c * 0.12 + n * 0.09 - joint * 0.19 - tie * 0.23 - pit,
    n * 0.13 + c * 0.4 - joint * 0.46 - tie * 1.4 - pit,
    0.79 + c * 0.18 + n * 0.12,
  );
});

function masonry(brick: boolean): Finish {
  return (s, u, v, n, c) => {
    const rows = brick ? 16 : 8;
    const row = Math.floor(v * rows);
    const col = u * (brick ? 6 : 4) + (row % 2) * 0.5;
    const tone = variation(Math.floor(col), row);
    const dist =
      Math.min((edge(col) * size) / (brick ? 6 : 4), (edge(v * rows) * size) / rows) + c * 1.6 + n;
    const face = saturate((dist - (brick ? 3 : 0.9)) / 2);
    const light = 0.84 + tone * 0.28 + c * 0.23 + n * 0.13;
    const block = brick ? (tone > 0.6 ? 0xba704f : 0x99543e) : 0x686c70;
    paint(
      s,
      block,
      light,
      face * 1.5 + n * 0.21 + c * 0.65,
      brick ? 0.86 + n * 0.14 : 0.54 + c * 0.38 + n * 0.13,
    );
    const mortar = (brick ? 164 : 38) * light;
    s.r = face * s.r + (1 - face) * mortar;
    s.g = face * s.g + (1 - face) * mortar;
    s.b = face * s.b + (1 - face) * mortar * 0.93;
    s.rough += 0.16 * (1 - face);
  };
}

export const createBrickPBR = cached(masonry(true));
export const createPaverPBR = cached(masonry(false));

export const createOakSlatsPBR = cached((s, u, v, n, c) => {
  const slat = u * 24;
  const face = saturate((edge(slat) - 0.055) * 18);
  const ring = Math.sin(slat * 56.55 + Math.sin(12.566 * v + slat * 6.283) * 1.6 + c * 2);
  const tint = 0.84 + 0.22 * variation(Math.floor(slat), 3) + ring * 0.056 + n * 0.08 + c * 0.08;
  paint(
    s,
    0xce945c,
    tint * (0.19 + 0.81 * face),
    face * 2 + ring * 0.04 + n * 0.06,
    0.58 + 0.08 * ring + n * 0.07,
  );
});

export const createCorrugatedSteelPBR = cached((s, u, v, n, c) => {
  const rib = saturate((edge(u * 16) - 0.1) * 6);
  const brush = variation(2, Math.floor(v * size));
  paint(
    s,
    0x87939b,
    0.77 + 0.22 * rib + n * 0.04 + c * 0.09,
    rib * 2.8 + n * 0.04,
    0.41 + brush * 0.12 + c * 0.06,
  );
});

export const createPaperMicroGrainPBR = cached((s, u, v, n, c) => {
  const fiber = variation(Math.floor(u * 256), Math.floor(v * size)) - 0.5;
  paint(
    s,
    0xfffefb,
    0.99 + n * 0.014,
    n * 0.045 + fiber * 0.035 + c * 0.024,
    0.972 + n * 0.045 + fiber * 0.02,
  );
});

export const createTerrazzoFloorPBR = cached((s, u, v, n, c) => {
  const x = u * 320,
    y = v * 320;
  const chip = variation(Math.floor(x), Math.floor(y));
  const stone = Math.hypot(fract(x) - 0.5, fract(y) - 0.5) < chip * 0.41 + n * 0.1;
  const tint = stone ? 0.7 + variation(Math.floor(y), Math.floor(x)) * 0.52 : 1;
  paint(
    s,
    0xc0b9ae,
    tint + n * 0.045 + c * 0.08,
    n * 0.028 + c * 0.07,
    0.34 + c * 0.15 + (stone ? 0.07 : 0),
  );
});

// r188 exposes GTAO only for the node renderer. Integrate the two horizons of
// each view-space slice directly from the WebGL composer's resolved depth.
export class GTAOPass extends ShaderPass {
  constructor(private readonly camera: PerspectiveCamera) {
    super({
      name: "StudioGTAO",
      uniforms: {
        tDiffuse: { value: null },
        depthMap: { value: null },
        inverseProjection: { value: null },
      },
      vertexShader: `varying vec2 tc;
        void main(){ tc=uv; gl_Position=vec4(position.xy,0.,1.); }`,
      fragmentShader: `
        varying vec2 tc;
        uniform sampler2D tDiffuse,depthMap;
        uniform mat4 inverseProjection;
        vec3 positionAt(vec2 uv) {
          vec4 p=inverseProjection*vec4(uv*2.-1.,texture2D(depthMap,uv).r*2.-1.,1.);
          return p.xyz/p.w;
        }
        float horizon(vec3 p,vec3 view,vec2 delta,float baseline) {
          float h=baseline;
          for(int i=1;i<=5;i++){
            vec2 uv=tc+delta*float(i*i)/25.;
            if(any(lessThan(uv,vec2(0.)))||any(greaterThan(uv,vec2(1.)))) break;
            vec3 d=positionAt(uv)-p;
            float r=length(d);
            float sampleCos=(dot(view,d)-0.002)/max(0.0001,r);
            h=mix(max(h,sampleCos),h,smoothstep(0.04,0.32,r));
          }
          return acos(clamp(h,-1.,1.));
        }
        float integral(float h,float gamma) {
          return 0.25*(-cos(2.*h-gamma)+cos(gamma)+2.*h*sin(gamma));
        }
        void main(){
          vec4 color=texture2D(tDiffuse,tc);
          vec3 p=positionAt(tc);
          vec3 n=normalize(cross(dFdx(p),dFdy(p)));
          if(p.z < -40.) {gl_FragColor=color;return;}
          vec3 view=normalize(-p);
          float visibility=0.;
          for(int i=0;i<4;i++){
            float angle=(float(i)+0.25)*0.785398;
            vec2 dir=vec2(cos(angle),sin(angle));
            vec3 axis=normalize(cross(view,vec3(dir,0.)));
            vec3 tangent=cross(axis,view);
            vec3 projected=n-axis*dot(n,axis);
            float gamma=atan(dot(projected,tangent),max(0.0001,dot(n,view)));
            vec2 delta=dir*0.16/(-p.z*vec2(inverseProjection[0][0],inverseProjection[1][1]));
            float a=horizon(p,view,delta,-sin(gamma));
            float b=-horizon(p,view,-delta,sin(gamma));
            visibility+=length(projected)*(integral(a,gamma)+integral(b,gamma));
          }
          gl_FragColor=vec4(color.rgb*mix(0.32,1.,clamp(visibility*0.25,0.,1.)),color.a);
        }`,
    });
  }
  override render(
    renderer: WebGLRenderer,
    write: WebGLRenderTarget,
    read: WebGLRenderTarget,
    dt: number,
    maskActive: boolean,
  ) {
    const { depthMap, inverseProjection } = this.uniforms;
    if (depthMap) depthMap.value = read.depthTexture;
    if (inverseProjection) inverseProjection.value = this.camera.projectionMatrixInverse;
    super.render(renderer, write, read, dt, maskActive);
  }
}
