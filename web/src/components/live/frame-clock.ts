export function newSessionId(): string {
  if (typeof crypto.randomUUID === "function") return crypto.randomUUID();
  return `tab-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export const sleep = (ms: number) => new Promise((resolve) => window.setTimeout(resolve, ms));

/** Monotonic per-stream camera frame counter; `seq` only advances on a fresh frame. */
export interface FrameClock {
  seq: number;
  captureMs: number;
  mediaTime: number;
}

export const newFrameClock = (): FrameClock => ({ seq: 0, captureMs: 0, mediaTime: -1 });

/** Counts presented frames via requestVideoFrameCallback; false when the browser lacks it. */
export function watchVideoFrames(
  video: HTMLVideoElement,
  clock: () => FrameClock,
  active: () => boolean,
): boolean {
  if (typeof video.requestVideoFrameCallback !== "function") return false;
  const onFrame = (now: number) => {
    if (!active()) return;
    const current = clock();
    current.seq += 1;
    current.captureMs = now;
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
  return true;
}

/** Fallback when frame callbacks are missing: treat any `currentTime` advance as a new frame. */
export function tickByMediaTime(video: HTMLVideoElement, clock: FrameClock): void {
  if (video.currentTime === clock.mediaTime) return;
  clock.mediaTime = video.currentTime;
  clock.seq += 1;
  clock.captureMs = performance.now();
}
