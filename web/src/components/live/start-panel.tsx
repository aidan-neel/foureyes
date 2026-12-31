import { Broadcast, Image as ImageIcon, VideoCamera } from "@phosphor-icons/react";
import { type FormEvent, useState } from "react";
import { Button } from "../ui/button";
import { Spinner } from "../ui/status";
import type { LiveSession } from "./use-live-session";

interface StartPanelProps {
  readonly session: LiveSession;
  readonly onUpload: () => void;
}

export function StreamForm({ onOpen }: { readonly onOpen: (url: string) => void }) {
  const [url, setUrl] = useState("");
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (url.trim()) onOpen(url.trim());
  };
  return (
    <form onSubmit={submit} className="fade-in flex w-full gap-2">
      <input
        // biome-ignore lint/a11y/noAutofocus: opened by its own button, and the field is the whole form.
        autoFocus
        type="text"
        inputMode="url"
        autoCapitalize="none"
        autoComplete="off"
        spellCheck={false}
        value={url}
        onChange={(event) => setUrl(event.target.value)}
        placeholder="rtsp://"
        aria-label="Stream address"
        className="h-8 min-w-0 flex-1 rounded-lg bg-field px-3 text-ink outline-none placeholder:text-faint focus-visible:outline-2 focus-visible:outline-offset-0 focus-visible:outline-ink touch:h-11 touch:rounded-xl touch:text-[16px]"
      />
      <Button type="submit" disabled={!url.trim()}>
        Open
      </Button>
    </form>
  );
}

export function StartPanel({ session, onUpload }: StartPanelProps) {
  const [askingStream, setAskingStream] = useState(false);
  const { problem, starting } = session;

  return (
    <div className="view-in absolute inset-0 flex flex-col items-center justify-center gap-5 px-5 text-center max-md:pb-4 md:rounded-[10px] md:bg-shell">
      <div className="max-md:my-auto">
        <h1 className="text-headline font-semibold text-balance text-ink">
          {problem?.title ?? "Try a patch live"}
        </h1>
        <p className="mt-1 text-pretty text-dim touch:text-[15px] touch:leading-[22px]">
          {problem?.detail ?? "Point the camera at a person, then tap them."}
        </p>
      </div>
      <div className="flex w-full flex-col gap-2 md:max-w-62">
        <Button
          variant="key"
          aria-busy={starting}
          onClick={starting ? undefined : () => void session.startCamera()}
        >
          {starting ? (
            <Spinner small />
          ) : (
            <VideoCamera weight="fill" aria-hidden className="size-4" />
          )}
          {starting ? "Starting" : problem ? "Try again" : "Start camera"}
        </Button>
        <Button className="md:bg-raised" onClick={onUpload}>
          <ImageIcon aria-hidden className="size-4" />
          Upload photo
        </Button>
        {askingStream ? (
          <StreamForm onOpen={(url) => void session.openStream(url)} />
        ) : (
          <Button variant="plain" onClick={() => setAskingStream(true)}>
            <Broadcast aria-hidden className="size-4" />
            Open stream
          </Button>
        )}
      </div>
    </div>
  );
}
