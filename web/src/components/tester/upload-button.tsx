import { Upload } from "@mynaui/icons-react";
import { Button, toast } from "@neel-ui/react";
import { useRef, useState } from "react";
import { uploadImage } from "../../api/client";
import type { UploadRole } from "../../api/photoreal-schema";
import { errorMessage } from "../../hooks/use-resource";
import type { UploadedImage } from "./selection";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const ACCEPTED_TYPES = ["image/png", "image/jpeg"];

function uploadProblem(file: File): string | null {
  if (!ACCEPTED_TYPES.includes(file.type)) {
    return `${file.name} is not a PNG or JPEG. Save it as PNG or JPEG and upload it again.`;
  }

  if (file.size > MAX_UPLOAD_BYTES) {
    return `${file.name} is larger than 10 MB. Resize or recompress it and upload it again.`;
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

  const upload = async (file: File) => {
    const problem = uploadProblem(file);
    if (problem) {
      toast.error(problem);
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
      toast.error(`Upload failed: ${errorMessage(cause)}`);
    } finally {
      setPending(false);
    }
  };

  return (
    <>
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
    </>
  );
}
