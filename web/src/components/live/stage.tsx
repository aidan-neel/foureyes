import { type CSSProperties, type ReactNode, useState } from "react";
import type { LiveFrameResponse } from "../../api/schema";
import { cx } from "../../lib/cx";
import { Split } from "../ui/split";
import { Spinner } from "../ui/status";
import { frameSize, type Target } from "./geometry";
import type { Layer } from "./options";
import { CameraOverlay, DefendedOverlay, PatchOverlay } from "./overlay";
import type { LiveSession } from "./use-live-session";
import { useVideoSize } from "./use-video-size";

interface StageProps {
  readonly session: LiveSession;
  readonly layer: Layer;
  readonly compare: boolean;
  readonly patchScale: number;
  readonly showBoxes: boolean;
  readonly onPlace: (target: Target) => void;
  /** Controls under the picture, or over its lower edge when the screen is short. */
  readonly tools?: ReactNode;
  readonly children?: ReactNode;
}

const layerImage = (frame: LiveFrameResponse | null, layer: Layer) => {
  if (!frame) return null;
  if (layer === "defended") return frame.after_jpeg_b64;
  if (layer === "heatmap") return frame.heatmap_jpeg_b64;
  if (layer === "xray") return frame.xray?.composite_jpeg_b64 ?? null;
  return frame.before_jpeg_b64;
};

const fillClass = "absolute inset-0 size-full object-cover";

const LAYER_ALT: Record<Layer, string> = {
  camera: "Camera",
  defended: "Frame with the patch masked",
  heatmap: "Heatmap of the patch",
  xray: "X-ray of the detector",
};

export function Stage({
  session,
  layer,
  compare,
  patchScale,
  showBoxes,
  onPlace,
  tools,
  children,
}: StageProps) {
  const { source, frame, picture, videoRef } = session;
  const video = useVideoSize(videoRef);
  const [stream, setStream] = useState({ width: 16, height: 9 });
  const sizes = { none: stream, camera: video ?? { width: 4, height: 3 }, photo: picture, stream };
  const size = sizes[source] ?? stream;
  const local = layer === "camera" && source !== "stream";
  const image = local ? null : layerImage(frame, layer);
  const boxes = { size: frameSize(size.width, size.height), session };
  const camera = (
    <CameraOverlay
      {...boxes}
      patchScale={patchScale}
      showBoxes={showBoxes}
      onPlace={source === "stream" ? undefined : onPlace}
    />
  );
  const picked =
    source === "none" ? null : (
      <>
        {image ? (
          <img
            src={image}
            alt={LAYER_ALT[layer]}
            onLoad={({ currentTarget: { naturalWidth: width, naturalHeight: height } }) => {
              if (source === "stream" && width / height !== stream.width / stream.height) {
                setStream({ width, height });
              }
            }}
            className={fillClass}
          />
        ) : null}
        {layer === "camera" ? camera : null}
        {layer === "heatmap" && image ? <PatchOverlay {...boxes} /> : null}
        {layer === "defended" && image && showBoxes ? <DefendedOverlay {...boxes} /> : null}
      </>
    );
  const style = { "--ratio": size.width / size.height } as CSSProperties;

  return (
    <div
      className={cx(
        "@container-size relative grid min-h-0 flex-1 place-items-center",
        size.width < size.height && "max-md:items-start",
      )}
    >
      <div
        style={style}
        className={cx(
          "relative aspect-(--ratio) w-[min(100cqw,calc(100cqh*var(--ratio)))] overflow-hidden rounded-[10px] bg-stage max-md:rounded-none",
          source === "none" ? "invisible" : "stage-in",
        )}
      >
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className={cx(fillClass, source !== "camera" && "hidden")}
        />
        {source === "photo" && picture ? (
          <img src={picture.src} alt="Uploaded" className="absolute inset-0 size-full" />
        ) : null}
        {image && compare && layer !== "camera" && frame ? (
          <Split
            leftName="camera"
            left={
              <>
                <img src={frame.before_jpeg_b64} alt="Camera" className={fillClass} />
                {camera}
              </>
            }
            right={picked}
          />
        ) : (
          picked
        )}
      </div>
      {tools}
      {session.flipping ? <Spinner label="Switching camera" className="absolute" /> : null}
      {children}
    </div>
  );
}
