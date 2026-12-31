import { DownloadSimple } from "@phosphor-icons/react";
import type { LiveDownloadFile } from "../../api/schema";
import { formatBytes } from "../../lib/format";

export function FileList({ files }: { readonly files: readonly LiveDownloadFile[] }) {
  if (files.length === 0) return <p className="py-1 text-dim">No files</p>;
  return (
    <ul className="-mx-2 flex flex-col">
      {files.map((file) => (
        <li key={file.id}>
          <a
            href={file.url}
            download={file.filename}
            className="group flex min-h-11 items-center gap-3 rounded-lg px-2 py-1.5 transition-colors duration-100 hover:bg-field max-md:min-h-14 max-md:text-[15px]"
          >
            <span className="min-w-0 flex-1">
              <span className="block font-medium wrap-anywhere text-ink">{file.filename}</span>
              <span className="block text-dim tabular-nums">{formatBytes(file.size_bytes)}</span>
            </span>
            <DownloadSimple
              aria-hidden
              className="size-4 shrink-0 text-dim transition-colors duration-100 group-hover:text-ink max-md:size-5"
            />
          </a>
        </li>
      ))}
    </ul>
  );
}
