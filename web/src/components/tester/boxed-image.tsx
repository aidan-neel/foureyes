import { Dialog, DialogBody, DialogContent, DialogHeader, DialogTitle } from "@neel-ui/react";
import { useState } from "react";
import type { Box, PersonBox } from "../../api/photoreal-schema";
import { formatConf } from "../../lib/format";

export interface Region {
  readonly box: Box;
  readonly label: string;
}

interface Scene {
  readonly src: string;
  readonly width: number;
  readonly height: number;
  readonly people: readonly PersonBox[];
  readonly region: Region | null;
  readonly boxLabel: string;
}

interface TagProps {
  readonly box: Box;
  readonly text: string;
  readonly size: number;
  readonly below?: boolean;
  readonly limit: number;
  readonly className: string;
}

function Tag({ box, text, size, below = false, limit, className }: TagProps) {
  const height = size * 1.4;
  const width = text.length * size * 0.62 + size * 0.8;
  const preferred = below ? box.y2 : box.y1 - height;
  const y = Math.min(Math.max(preferred, 0), limit - height);

  return (
    <g>
      <rect x={box.x1} y={y} width={width} height={height} className={className} />
      <text
        x={box.x1 + size * 0.4}
        y={y + size * 1.05}
        fontSize={size}
        className="fill-white font-mono"
      >
        {text}
      </text>
    </g>
  );
}

function BoxLayer({ width, height, people, region, boxLabel }: Omit<Scene, "src">) {
  const size = Math.max(width, height) / 48;

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 size-full"
    >
      {region ? (
        <g>
          <rect
            x={region.box.x1}
            y={region.box.y1}
            width={region.box.x2 - region.box.x1}
            height={region.box.y2 - region.box.y1}
            fill="none"
            strokeWidth={1.5}
            strokeDasharray="6 4"
            vectorEffect="non-scaling-stroke"
            className="stroke-white/80"
          />
          <Tag
            box={region.box}
            text={region.label}
            size={size * 0.9}
            below
            limit={height}
            className="fill-black/60"
          />
        </g>
      ) : null}
      {people.map((person) => (
        <g key={`${person.x1}-${person.y1}-${person.x2}-${person.y2}`}>
          <rect
            x={person.x1}
            y={person.y1}
            width={person.x2 - person.x1}
            height={person.y2 - person.y1}
            fill="none"
            strokeWidth={2}
            vectorEffect="non-scaling-stroke"
            className="stroke-primary"
          />
          <Tag
            box={person}
            text={`${boxLabel} ${formatConf(person.confidence)}`}
            size={size}
            limit={height}
            className="fill-primary"
          />
        </g>
      ))}
    </svg>
  );
}

function SceneView({
  scene,
  alt,
  maxHeight,
}: {
  readonly scene: Scene;
  readonly alt: string;
  readonly maxHeight: string;
}) {
  const ratio = scene.width / scene.height;

  return (
    <div
      className="relative mx-auto overflow-hidden rounded-card bg-chrome shadow-[inset_0_0_0_1px_var(--color-line)]"
      style={{
        aspectRatio: `${scene.width} / ${scene.height}`,
        width: `min(100%, calc(${maxHeight} * ${ratio}))`,
      }}
    >
      <img src={scene.src} alt={alt} draggable={false} className="absolute inset-0 size-full" />
      <BoxLayer
        width={scene.width}
        height={scene.height}
        people={scene.people}
        region={scene.region}
        boxLabel={scene.boxLabel}
      />
    </div>
  );
}

interface BoxedImageProps extends Scene {
  readonly title: string;
  readonly caption: string;
}

export function BoxedImage({ title, caption, ...scene }: BoxedImageProps) {
  const [open, setOpen] = useState(false);

  return (
    <figure className="flex min-w-0 flex-col gap-1.5">
      <figcaption className="flex items-baseline justify-between gap-2 text-meta">
        <span className="font-medium text-fg text-label">{title}</span>
        <span className="truncate text-fg-muted">{caption}</span>
      </figcaption>
      <button
        type="button"
        onClick={() => setOpen(true)}
        aria-label={`Zoom ${title.toLowerCase()} image`}
        className="block w-full cursor-zoom-in rounded-card outline-none focus-visible:ring-2 focus-visible:ring-primary"
      >
        <SceneView scene={scene} alt={`${title} image`} maxHeight="70dvh" />
      </button>
      <Dialog open={open} onOpenChange={setOpen}>
        <DialogContent size="full">
          <DialogHeader>
            <DialogTitle>{`${title} · ${scene.width}×${scene.height}`}</DialogTitle>
          </DialogHeader>
          <DialogBody className="grid place-items-center pb-5">
            <div className="w-full" style={{ maxWidth: `${scene.width * 2}px` }}>
              <SceneView scene={scene} alt={`${title} image, zoomed`} maxHeight="80dvh" />
            </div>
          </DialogBody>
        </DialogContent>
      </Dialog>
    </figure>
  );
}
