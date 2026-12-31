import { useState } from "react";
import { renderTest } from "../../api/client";
import type { Catalog, Objective, RenderResponse, UploadRole } from "../../api/photoreal-schema";
import { morph } from "../../lib/morph";
import { reportFailure } from "../ui/toaster";
import {
  initialSelection,
  type PhotoChoice,
  reconcile,
  renderRequest,
  type Selection,
} from "./selection";
import { upload } from "./upload";

interface Rendered {
  readonly response: RenderResponse;
  readonly photo: PhotoChoice;
}

export function useTester(catalog: Catalog) {
  const [selection, setSelection] = useState<Selection>(() => initialSelection(catalog));
  const [rendered, setRendered] = useState<Rendered | null>(null);
  const [pending, setPending] = useState(false);
  const [uploading, setUploading] = useState<UploadRole | null>(null);
  const request = renderRequest(catalog, selection);

  const change = (next: Partial<Selection>) =>
    setSelection((current) => reconcile(catalog, { ...current, ...next }));

  const render = async () => {
    const { photo } = selection;
    if (!request || !photo) return;
    setPending(true);
    try {
      const response = await renderTest(request);
      morph(() => setRendered({ response, photo }));
    } catch (cause) {
      reportFailure("Render failed", cause);
    } finally {
      setPending(false);
    }
  };

  const uploadFile = async (role: UploadRole, file: File) => {
    setUploading(role);
    try {
      const image = await upload(role, file);
      const old = role === "photo" ? selection.uploadedPhoto : selection.uploadedPatch;
      if (old) URL.revokeObjectURL(old.previewUrl);
      if (role === "photo") {
        setRendered(null);
        change({ uploadedPhoto: image, photo: { source: "upload" } });
      } else {
        change({
          uploadedPatch: { ...image, objective: "fni" },
          patch: { source: "upload" },
          printedSizeIn: null,
        });
      }
    } catch (cause) {
      reportFailure("Upload failed", cause);
    } finally {
      setUploading(null);
    }
  };

  const setObjective = (objective: Objective) => {
    const { uploadedPatch } = selection;
    if (uploadedPatch) change({ uploadedPatch: { ...uploadedPatch, objective } });
  };

  // A new photo clears the last result: it would show someone else's picture.
  const result = rendered && samePhoto(rendered.photo, selection.photo) ? rendered.response : null;

  return {
    selection,
    change,
    setObjective,
    uploadFile,
    uploading,
    render: () => void render(),
    canRender: request !== null && !pending,
    pending,
    result,
  };
}

const samePhoto = (a: PhotoChoice, b: PhotoChoice | null) =>
  a.source === "gallery" ? b?.source === "gallery" && a.id === b.id : b?.source === "upload";

export type Tester = ReturnType<typeof useTester>;
