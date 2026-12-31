import { X } from "@phosphor-icons/react";
import {
  Toast,
  ToastClose,
  ToastDescription,
  ToastRegion,
  ToastTitle,
  toast,
} from "@ui-sdk/react/toast";
import { errorMessage } from "../../hooks/use-resource";
import { cx } from "../../lib/cx";
import { panelClass } from "./fields";

export function reportFailure(title: string, cause?: unknown) {
  toast.error(title, cause === undefined ? {} : { description: errorMessage(cause) });
}

export function Toaster() {
  return (
    <ToastRegion maxVisible={3}>
      {() => (
        <Toast className={cx(panelClass, "flex list-none items-center gap-3 py-2.5 pr-2 pl-4")}>
          <span className="min-w-0 flex-1 text-body">
            <ToastTitle className="font-medium" />
            <ToastDescription className="line-clamp-3 text-dim" />
          </span>
          <ToastClose
            aria-label="Dismiss"
            className="ghost grid size-7 shrink-0 place-items-center rounded-md touch:size-11"
          >
            <X size={12} weight="bold" aria-hidden />
          </ToastClose>
        </Toast>
      )}
    </ToastRegion>
  );
}
