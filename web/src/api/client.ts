import type { z } from "zod";
import {
  catalogSchema,
  type RenderRequest,
  renderRequestSchema,
  renderResponseSchema,
  type UploadRole,
  uploadResponseSchema,
} from "./photoreal-schema";
import { defenseSchema, healthSchema } from "./schema";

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

export const getDefense = () => request("/api/defense", defenseSchema);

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
