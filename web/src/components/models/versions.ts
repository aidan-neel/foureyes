import type { LiveDefenseStatus, LiveDownloadFile, LiveVersionInfo } from "../../api/schema";

export interface ModelVersion {
  readonly id: string;
  readonly name: string;
  readonly note: string;
  readonly frozen: string;
  readonly info: LiveVersionInfo;
  readonly files: readonly LiveDownloadFile[];
}

const day = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", timeZone: "UTC" });

function formatDay(iso: string | null) {
  if (!iso) return "–";
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? "–" : day.format(date);
}

/** Files carry no version field, only a label such as `v13 Operating Points JSON`. */
const fileVersion = (file: LiveDownloadFile) => /v\d+/.exec(file.label)?.[0];

export const modelVersions = (status: LiveDefenseStatus): ModelVersion[] =>
  status.available_versions.map((info) => ({
    id: info.id,
    name: info.id,
    note: /\((.+)\)/.exec(info.label)?.[1] ?? "",
    frozen: formatDay(info.frozen_utc),
    info,
    files: status.downloads.filter((file) => fileVersion(file) === info.id),
  }));
