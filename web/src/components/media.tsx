import {
  cn,
  Dialog,
  DialogBody,
  DialogContent,
  DialogHeader,
  DialogTitle,
  Skeleton,
  SkeletonGroup,
} from "@neel-ui/react";
import { type ReactNode, useState } from "react";

const FRAME = "overflow-hidden rounded-card bg-chrome shadow-[inset_0_0_0_1px_var(--color-line)]";

interface FrameProps {
  readonly children: ReactNode;
  readonly className?: string | undefined;
}

export function Frame({ children, className }: FrameProps) {
  return <div className={cn(FRAME, className)}>{children}</div>;
}

export function FrameEmpty({ label }: { readonly label: string }) {
  return (
    <div className="grid size-full min-h-24 place-items-center text-fg-faint text-meta">
      {label}
    </div>
  );
}

interface ImageDialogProps {
  readonly src: string | null;
  readonly title: string;
  readonly onClose: () => void;
}

export function ImageDialog({ src, title, onClose }: ImageDialogProps) {
  return (
    <Dialog open={src !== null} onOpenChange={(open) => (open ? undefined : onClose())}>
      <DialogContent size="full">
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
        </DialogHeader>
        <DialogBody className="grid place-items-center pb-5">
          {src ? (
            <img
              src={src}
              alt={title}
              className="max-h-full max-w-full rounded-card object-contain"
              draggable={false}
            />
          ) : null}
        </DialogBody>
      </DialogContent>
    </Dialog>
  );
}

interface ZoomImageProps {
  readonly src: string | null;
  readonly title: string;
  readonly aspect?: string | undefined;
  readonly className?: string | undefined;
}

export function ZoomImage({ src, title, aspect = "aspect-[4/3]", className }: ZoomImageProps) {
  const [open, setOpen] = useState(false);

  return (
    <figure className={cn("flex min-w-0 flex-col gap-1.5", className)}>
      {src ? (
        <button
          type="button"
          onClick={() => setOpen(true)}
          aria-label={`Zoom ${title}`}
          className={cn(
            FRAME,
            aspect,
            "group block w-full cursor-zoom-in outline-none transition-shadow focus-visible:ring-2 focus-visible:ring-primary",
          )}
        >
          <img
            src={src}
            alt={title}
            loading="lazy"
            draggable={false}
            className="size-full object-contain transition-transform duration-200 ease-out group-hover:scale-[1.015] motion-reduce:transition-none"
          />
        </button>
      ) : (
        <Frame className={aspect}>
          <FrameEmpty label="Not rendered" />
        </Frame>
      )}
      <figcaption className="text-fg-muted text-meta">{title}</figcaption>
      <ImageDialog src={open ? src : null} title={title} onClose={() => setOpen(false)} />
    </figure>
  );
}

interface StatProps {
  readonly label: string;
  readonly value: ReactNode;
}

export function Stat({ label, value }: StatProps) {
  return (
    <div className="flex min-w-0 flex-col gap-0.5">
      <dt className="truncate text-fg-muted text-meta">{label}</dt>
      <dd className="truncate font-mono text-label tabular-nums">{value}</dd>
    </div>
  );
}

const SKELETON_KEYS = ["a", "b", "c", "d", "e", "f", "g", "h"] as const;

interface SkeletonGridProps {
  readonly label: string;
  readonly aspect: string;
  readonly className: string;
}

export function SkeletonGrid({ label, aspect, className }: SkeletonGridProps) {
  return (
    <SkeletonGroup label={label} delayMs={120} className={className}>
      {SKELETON_KEYS.map((key) => (
        <Skeleton key={key} className={cn(aspect, "w-full rounded-card")} />
      ))}
    </SkeletonGroup>
  );
}
