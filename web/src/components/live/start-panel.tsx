import { ArrowUp, Image as ImageIcon, VideoCamera } from "@phosphor-icons/react";
import { type FormEvent, useState } from "react";
import type { GalleryPhoto } from "../../api/photoreal-schema";
import { cx } from "../../lib/cx";
import { Button, IconButton } from "../ui/button";
import { Spinner } from "../ui/status";
import { DetectorPicks, type DetectorProps } from "./detector-options";
import type { LiveSession } from "./use-live-session";

interface StartPanelProps {
  readonly session: LiveSession;
  readonly detector: DetectorProps;
  readonly samples: readonly GalleryPhoto[];
  readonly onUpload: () => void;
  readonly onSample: (id: string) => void;
}

type ComposerProps = Pick<StartPanelProps, "session" | "detector" | "onUpload">;

/** One box for every source. A typed address turns the camera button into the stream button. */
function Composer({ session, detector, onUpload }: ComposerProps) {
  const { starting, problem } = session;
  const [url, setUrl] = useState("");
  const address = url.trim();
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (starting) return;
    if (address) void session.openStream(address);
    else void session.startCamera();
  };
  return (
    <form
      onSubmit={submit}
      className="card overflow-hidden border-edge shadow-none transition-colors duration-100 focus-within:border-faint"
    >
      <input
        type="text"
        inputMode="url"
        autoCapitalize="none"
        autoComplete="off"
        spellCheck={false}
        value={url}
        onChange={(event) => setUrl(event.target.value)}
        placeholder="rtsp:// stream, or start the camera"
        aria-label="Stream address"
        className="block h-16 w-full bg-transparent px-4 pb-3 text-title text-ink outline-none placeholder:text-faint touch:text-[16px] short:h-11 short:pb-0"
      />
      <div className="flex items-center gap-1 p-2 max-md:flex-wrap">
        <DetectorPicks {...detector} />
        <span className="ml-auto flex items-center gap-1.5 max-md:w-full max-md:pt-1">
          <IconButton icon={ImageIcon} label="Upload photo" side="top" onClick={onUpload} />
          <Button
            type="submit"
            variant="key"
            aria-busy={starting}
            className="max-md:flex-1 md:rounded-full md:px-3"
          >
            {starting ? (
              <Spinner small />
            ) : address ? (
              <ArrowUp weight="bold" aria-hidden className="size-3.5 touch:size-[18px]" />
            ) : (
              <VideoCamera weight="fill" aria-hidden className="size-3.5 touch:size-[18px]" />
            )}
            {starting
              ? "Starting"
              : address
                ? "Open stream"
                : problem
                  ? "Try again"
                  : "Start camera"}
          </Button>
        </span>
      </div>
    </form>
  );
}

function Sample({ photo, onOpen }: { readonly photo: GalleryPhoto; readonly onOpen: () => void }) {
  return (
    <button
      type="button"
      onClick={onOpen}
      className="group flex items-center gap-3 rounded-[10px] p-1.5 text-left transition-colors duration-100 hover:bg-hover touch:text-[15px]"
    >
      <img
        src={photo.thumb_url}
        alt=""
        loading="lazy"
        className="h-14 w-[84px] shrink-0 rounded-lg border border-line bg-field object-cover touch:h-16 touch:w-24"
      />
      <span className="min-w-0">
        <span className="block truncate text-ink">{photo.label}</span>
        <span className="block truncate text-dim tabular-nums">
          {photo.width} × {photo.height}
        </span>
      </span>
    </button>
  );
}

export function StartPanel({ samples, onSample, ...composer }: StartPanelProps) {
  const { problem } = composer.session;
  return (
    <div className="no-scrollbar h-full overflow-y-auto overscroll-contain">
      <div className="mx-auto flex w-full max-w-[720px] flex-col px-4 pt-[min(12dvh,112px)] pb-8 max-md:px-5 max-md:pt-8 short:pt-4">
        <div className="mb-4 px-1">
          <h1 className={cx("text-headline font-medium text-balance", problem && "text-danger")}>
            {problem?.title ?? "Find patches live"}
          </h1>
          <p className="mt-0.5 text-pretty text-dim touch:text-[15px] touch:leading-[22px]">
            {problem?.detail ?? "Point the camera at a person, then tap them."}
          </p>
        </div>
        <Composer {...composer} />
        <section aria-label="Samples" className="mt-8">
          <h2 className="mb-1.5 px-1.5 text-small text-dim max-md:text-body">Samples</h2>
          <div className="grid gap-0.5 sm:grid-cols-2">
            {samples.map((photo) => (
              <Sample key={photo.id} photo={photo} onOpen={() => onSample(photo.id)} />
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
