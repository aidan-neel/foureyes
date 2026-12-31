import { Image as ImageIcon, VideoCamera } from "@phosphor-icons/react";
import { type FormEvent, useState } from "react";
import type { GalleryPhoto } from "../../api/photoreal-schema";
import { Button } from "../ui/button";
import { Spinner } from "../ui/status";
import type { LiveSession } from "./use-live-session";

interface StartPanelProps {
  readonly session: LiveSession;
  readonly samples: readonly GalleryPhoto[];
  readonly onUpload: () => void;
  readonly onSample: (id: string) => void;
}

function StreamForm({ onOpen }: { readonly onOpen: (url: string) => void }) {
  const [url, setUrl] = useState("");
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (url.trim()) onOpen(url.trim());
  };
  return (
    <form onSubmit={submit} className="flex w-full gap-2">
      <input
        type="text"
        inputMode="url"
        autoCapitalize="none"
        autoComplete="off"
        spellCheck={false}
        value={url}
        onChange={(event) => setUrl(event.target.value)}
        placeholder="rtsp://"
        aria-label="Stream address"
        className="h-8 min-w-0 flex-1 rounded-md border border-line bg-field px-3 text-ink outline-none placeholder:text-faint focus-visible:outline-2 focus-visible:outline-offset-0 focus-visible:outline-brand touch:h-11 touch:rounded-lg touch:text-[16px]"
      />
      <Button type="submit" disabled={!url.trim()}>
        Open
      </Button>
    </form>
  );
}

export function StartPanel({ session, samples, onUpload, onSample }: StartPanelProps) {
  const { problem, starting } = session;

  return (
    <div className="absolute inset-0 grid grid-cols-[minmax(260px,340px)_1fr] bg-canvas max-md:block max-md:overflow-y-auto short:grid-cols-[240px_1fr]">
      <div className="flex flex-col gap-2 p-6 max-md:p-5 short:gap-1.5 short:overflow-y-auto short:p-3">
        <h1 className="text-headline font-semibold text-balance text-ink short:text-title">
          {problem?.title ?? "Find patches live"}
        </h1>
        {problem ? (
          <p className="text-pretty text-soft touch:text-[15px] touch:leading-[22px]">
            {problem.detail}
          </p>
        ) : null}
        <Button
          variant="key"
          aria-busy={starting}
          onClick={starting ? undefined : () => void session.startCamera()}
          className="mt-3 h-11 max-md:h-13"
        >
          {starting ? (
            <Spinner small />
          ) : (
            <VideoCamera weight="fill" aria-hidden className="size-4.5" />
          )}
          {starting ? "Starting" : problem ? "Try again" : "Start camera"}
        </Button>
        <Button className="h-11" onClick={onUpload}>
          <ImageIcon aria-hidden className="size-4.5" />
          Upload photo
        </Button>
        <h2 className="mt-4 font-semibold text-ink short:hidden">Stream</h2>
        <div className="short:hidden">
          <StreamForm onOpen={(url) => void session.openStream(url)} />
        </div>
      </div>
      <section
        aria-label="Samples"
        className="flex min-h-0 flex-col gap-3 border-line p-6 md:border-l md:overflow-y-auto max-md:border-t max-md:p-5 short:p-3"
      >
        <h2 className="font-semibold text-ink">Samples</h2>
        <div className="grid grid-cols-[repeat(auto-fill,minmax(132px,1fr))] gap-1.5 max-md:grid-cols-3">
          {samples.map(({ id, label, thumb_url }) => (
            <button
              key={id}
              type="button"
              aria-label={label}
              onClick={() => onSample(id)}
              className="aspect-square overflow-hidden rounded-md bg-field transition-[filter] duration-100 hover:brightness-115"
            >
              <img src={thumb_url} alt="" loading="lazy" className="size-full object-cover" />
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}
