export interface CameraChoice {
  readonly facing: "environment" | "user";
  readonly deviceId: string | null;
}

export interface CameraProblem {
  readonly title: string;
  readonly detail: string;
}

export const BACK_CAMERA: CameraChoice = { facing: "environment", deviceId: null };

const isTouch = () => window.matchMedia("(pointer: coarse)").matches;

export function openCamera({ facing, deviceId }: CameraChoice): Promise<MediaStream> {
  const lens = deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: facing } };
  return navigator.mediaDevices.getUserMedia({
    video: { ...lens, width: { ideal: 1280 }, height: { ideal: 960 } },
    audio: false,
  });
}

export const hasCameraApi = () => typeof navigator.mediaDevices?.getUserMedia === "function";

export async function listCameras(): Promise<string[]> {
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices
    .filter((device) => device.kind === "videoinput" && device.deviceId)
    .map((device) => device.deviceId);
}

/** Phones have several back lenses, so there the switch is front or back, not lens by lens. */
export function otherCamera(
  current: CameraChoice,
  stream: MediaStream | null,
  cameras: readonly string[],
): CameraChoice {
  if (isTouch()) {
    return { facing: current.facing === "user" ? "environment" : "user", deviceId: null };
  }
  const active = stream?.getVideoTracks()[0]?.getSettings().deviceId ?? current.deviceId;
  const next = cameras[(cameras.indexOf(active ?? "") + 1) % cameras.length];
  return { facing: current.facing, deviceId: next ?? null };
}

const PROBLEMS: Record<string, CameraProblem> = {
  NotAllowedError: {
    title: "Camera is blocked",
    detail: "Allow the camera for this site in your browser settings, then try again.",
  },
  NotFoundError: { title: "No camera found", detail: "Connect one, or upload a photo." },
  NotReadableError: {
    title: "Camera is busy",
    detail: "Close the other app that uses it, then try again.",
  },
};

export function cameraProblem(cause: unknown): CameraProblem {
  const name = cause instanceof DOMException ? cause.name : "";
  return (
    PROBLEMS[name] ?? {
      title: "Camera didn’t start",
      detail: cause instanceof Error ? cause.message : String(cause),
    }
  );
}

export const INSECURE_PAGE: CameraProblem = {
  title: "Camera needs HTTPS",
  detail: "Open Foureyes over https, or on this computer at 127.0.0.1.",
};
