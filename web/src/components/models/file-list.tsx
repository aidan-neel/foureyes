import { DownloadSimple } from "@phosphor-icons/react";
import type { LiveDownloadFile } from "../../api/schema";
import { formatBytes } from "../../lib/format";

export function FileList({ files }: { readonly files: readonly LiveDownloadFile[] }) {
  if (files.length === 0) return <p className="py-2.5 text-dim">No files</p>;
  return (
    <ul className="flex flex-col divide-y divide-line">
      {files.map((file) => (
        <li key={file.id}>
          <a
            href={file.url}
            download={file.filename}
            className="group flex min-h-11 items-center gap-3 py-2 touch:min-h-14 touch:text-[15px]"
          >
            <span className="min-w-0 flex-1">
              <span className="block wrap-anywhere text-ink">{file.filename}</span>
              <span className="block text-dim tabular-nums">{formatBytes(file.size_bytes)}</span>
            </span>
            <span className="cap flex h-7 shrink-0 items-center gap-1.5 rounded-md px-2.5 touch:h-11 touch:rounded-[10px] touch:px-4">
              <DownloadSimple aria-hidden className="size-3.5 touch:size-4" />
              Download
            </span>
          </a>
        </li>
      ))}
    </ul>
  );
}
