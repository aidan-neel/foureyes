import { Upload } from "@mynaui/icons-react";
import { Button, toast } from "@neel-ui/react";
import { useRef, useState } from "react";
import { uploadImage } from "../../api/client";
import type { UploadRole } from "../../api/photoreal-schema";
import { errorMessage } from "../../hooks/use-resource";
import type { UploadedImage } from "./selection";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const MIN_SIDE_PX = 256;
const MAX_SIDE_PX = 4096;
const ACCEPTED_TYPES = ["image/png", "image/jpeg"];

function fileProblem(file: File): string | null {
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return `${file.name} is not a PNG or JPEG. Save it as PNG or JPEG and upload it again.`;
  }

  if (file.size > MAX_UPLOAD_BYTES) {
    return `${file.name} is larger than 10 MB. Resize or recompress it and upload it again.`;
  }

  return null;
}

async function sizeProblem(file: File, kind: UploadRole): Promise<string | null> {
  let width: number;
  let height: number;
  try {
    const bitmap = await createImageBitmap(file);
    ({ width, height } = bitmap);
    bitmap.close();
  } catch {
    return `${file.name} could not be read as an image. Re-export it as PNG or JPEG.`;
  }

  const size = `${width}×${height} px`;
  if (kind === "patch" && width !== height) {
    return `The patch must be square, but ${file.name} is ${size}. Crop it to a square and upload it again.`;
  }

  if (Math.min(width, height) < MIN_SIDE_PX) {
    return `${file.name} is ${size}. Use an image at least ${MIN_SIDE_PX} px on each side.`;
  }

  if (Math.max(width, height) > MAX_SIDE_PX) {
    return `${file.name} is ${size}. Resize it to at most ${MAX_SIDE_PX} px on the long side.`;
  }

  return null;
}

interface UploadButtonProps {
  readonly kind: UploadRole;
  readonly label: string;
  readonly onUploaded: (image: UploadedImage) => void;
}

export function UploadButton({ kind, label, onUploaded }: UploadButtonProps) {
  const input = useRef<HTMLInputElement>(null);
  const [pending, setPending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);

  const fail = (message: string) => {
    setProblem(message);
    toast.error(message);
  };

  const upload = async (file: File) => {
    setProblem(null);
    const found = fileProblem(file) ?? (await sizeProblem(file, kind));
    if (found) {
      fail(found);
      return;
    }

    setPending(true);

    try {
      const stored = await uploadImage(kind, file);
      onUploaded({
        uploadId: stored.upload_id,
        name: file.name,
        previewUrl: URL.createObjectURL(file),
        width: stored.width,
        height: stored.height,
      });
    } catch (cause) {
      fail(`Upload failed: ${errorMessage(cause)}`);
    } finally {
      setPending(false);
    }
  };

  return (
    <div className="flex flex-col items-start gap-1">
      <input
        ref={input}
        type="file"
        accept={ACCEPTED_TYPES.join(",")}
        hidden
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = "";
          if (file) void upload(file);
        }}
      />
      <Button
        variant="ghost"
        size="sm"
        status={pending ? "pending" : "idle"}
        pendingLabel="Uploading…"
        onClick={() => input.current?.click()}
      >
        <Upload />
        {label}
      </Button>
      {problem ? (
        <p role="alert" className="text-danger text-meta">
          {problem}
        </p>
      ) : null}
    </div>
  );
}
