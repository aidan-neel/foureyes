import type { z } from "zod";
import {
  catalogSchema,
  type RenderRequest,
  renderRequestSchema,
  renderResponseSchema,
  type UploadRole,
  uploadResponseSchema,
} from "./photoreal-schema";
import {
  defenseSchema,
  type HeatmapStyle,
  healthSchema,
  type LiveFill,
  type LiveGate,
  type LiveMode,
  type LiveVersion,
  liveDefenseStatusSchema,
  liveFrameResponseSchema,
  liveResetResponseSchema,
  rtspStatusSchema,
  rtspStopSchema,
} from "./schema";
import {
  type StudioPathTraceRequest,
  studioCatalogSchema,
  studioDetectFrameResponseSchema,
  studioPathTraceRequestSchema,
  studioPathTraceResponseSchema,
} from "./studio3d-schema";
import { operatingPointsSchema } from "./version-schema";

async function errorDetail(response: Response): Promise<string> {
  const fallback =
    response.status >= 500
      ? "Server error. Try again."
      : `${response.status} ${response.statusText}`.trim();

  try {
    const body: unknown = await response.json();
    if (typeof body !== "object" || body === null || !("detail" in body)) return fallback;

    const { detail } = body;
    return typeof detail === "string" ? detail : fallback;
  } catch {
    return fallback;
  }
}

async function request<T>(path: string, schema: z.ZodType<T>, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init).catch((cause: unknown) => {
    throw cause instanceof TypeError ? new Error("Can’t reach the server.") : cause;
  });
  if (!response.ok) throw new Error(await errorDetail(response));

  return schema.parse(await response.json());
}

export const getHealth = () => request("/healthz", healthSchema);

export const getOperatingPoints = (url: string) => request(url, operatingPointsSchema);

export const getDefense = () => request("/api/defense", defenseSchema);

export const photoUrl = (id: string) => `/api/photoreal/photos/${encodeURIComponent(id)}/image`;

export const getPhotorealCatalog = () => request("/api/photoreal/catalog", catalogSchema);

export const uploadImage = (role: UploadRole, file: File) =>
  request(`/api/photoreal/uploads/${role}`, uploadResponseSchema, {
    method: "POST",
    headers: { "Content-Type": file.type },
    body: file,
  });

export const renderTest = (body: RenderRequest) =>
  request("/api/photoreal/render", renderResponseSchema, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(renderRequestSchema.parse(body)),
  });

export const getLiveDefenseStatus = () =>
  request("/api/defense/live/status", liveDefenseStatusSchema);

export interface LiveFrameParams {
  readonly version?: LiveVersion;
  readonly mode: LiveMode;
  readonly gate: LiveGate;
  readonly fill: LiveFill;
  readonly heatmapStyle: HeatmapStyle;
  readonly xray: boolean;
  readonly dilationPx: number;
  readonly pixelThreshold: number;
  readonly runYolo: boolean;
  readonly temporal: boolean;
  readonly sessionId: string;
  readonly sourceSeq?: number;
  readonly captureMs?: number;
}

function liveFrameQuery(params: LiveFrameParams): string {
  const query = new URLSearchParams({
    mode: params.mode,
    gate: params.gate,
    fill: params.fill,
    heatmap_style: params.heatmapStyle,
    xray: String(params.xray),
    dilation_px: String(params.dilationPx),
    pixel_threshold: String(params.pixelThreshold),
    run_yolo: String(params.runYolo),
    draw_boxes: "false",
    temporal: String(params.temporal),
    session_id: params.sessionId,
  });
  if (params.version) query.set("version", params.version);
  if (params.sourceSeq !== undefined) query.set("source_seq", String(params.sourceSeq));
  if (params.captureMs !== undefined) query.set("capture_ms", params.captureMs.toFixed(1));

  return query.toString();
}

export const analyzeLiveFrame = (image: Blob, params: LiveFrameParams) =>
  request(`/api/defense/live/frame?${liveFrameQuery(params)}`, liveFrameResponseSchema, {
    method: "POST",
    headers: { "Content-Type": image.type || "image/jpeg" },
    body: image,
  });

export const getRtspStatus = () => request("/api/defense/live/rtsp/status", rtspStatusSchema);

export const startRtspStream = (url: string) =>
  request("/api/defense/live/rtsp/start", rtspStatusSchema, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });

export const stopRtspStream = () =>
  request("/api/defense/live/rtsp/stop", rtspStopSchema, { method: "POST" });

export const analyzeRtspFrame = (params: LiveFrameParams) =>
  request(`/api/defense/live/rtsp/frame?${liveFrameQuery(params)}`, liveFrameResponseSchema, {
    method: "POST",
  });

export const resetLiveTracker = (sessionId: string) =>
  request(
    `/api/defense/live/reset?session_id=${encodeURIComponent(sessionId)}`,
    liveResetResponseSchema,
    { method: "POST" },
  );

export const getStudio3DCatalog = () => request("/api/studio3d/catalog", studioCatalogSchema);

export const pathtraceStudio3D = (body: StudioPathTraceRequest) =>
  request("/api/studio3d/pathtrace", studioPathTraceResponseSchema, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(studioPathTraceRequestSchema.parse(body)),
  });

export const detectStudio3DFrame = (
  image: Blob,
  models: readonly string[],
  runFoureyes: boolean,
) => {
  const query = new URLSearchParams({
    models: models.join(","),
    run_foureyes: String(runFoureyes),
  });
  return request(`/api/studio3d/detect-frame?${query}`, studioDetectFrameResponseSchema, {
    method: "POST",
    headers: { "Content-Type": image.type || "image/jpeg" },
    body: image,
  });
};
