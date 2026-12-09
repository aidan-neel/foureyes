import type { z } from "zod";
import {
  benchmarksSchema,
  type DatasetQuery,
  datasetSchema,
  defenseSchema,
  healthSchema,
  patchesSchema,
  type RenderRequest,
  renderResponseSchema,
  unloadSchema,
} from "./schema";

async function errorDetail(response: Response): Promise<string> {
  const fallback = `${response.status} ${response.statusText}`.trim();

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
  const response = await fetch(path, init);
  if (!response.ok) throw new Error(await errorDetail(response));

  return schema.parse(await response.json());
}

export const getHealth = () => request("/healthz", healthSchema);

export const unloadSim = () => request("/api/sim/unload", unloadSchema, { method: "POST" });

export const getPatches = () => request("/api/patches", patchesSchema);

export const getBenchmarks = () => request("/api/benchmarks", benchmarksSchema);

export const getDefense = () => request("/api/defense", defenseSchema);

export const renderSim = (body: RenderRequest, signal?: AbortSignal) =>
  request("/api/sim/render", renderResponseSchema, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    ...(signal ? { signal } : {}),
  });

export function getDataset(query: DatasetQuery, signal?: AbortSignal) {
  const params = new URLSearchParams({
    page: String(query.page),
    page_size: String(query.pageSize),
  });
  if (query.split) params.set("split", query.split);
  if (query.label) params.set("label", query.label);
  if (query.mode) params.set("mode", query.mode);
  if (query.targetClass) params.set("target_class", query.targetClass);

  return request(`/api/dataset?${params}`, datasetSchema, signal ? { signal } : undefined);
}
