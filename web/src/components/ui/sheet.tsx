import { X } from "@phosphor-icons/react";
import {
  Drawer,
  DrawerBackdrop,
  DrawerClose,
  DrawerContent,
  DrawerTitle,
} from "@ui-sdk/react/drawer";
import type { ReactNode } from "react";
import { cx } from "../../lib/cx";

interface SheetProps {
  readonly title: string;
  /** Keeps the picture behind the sheet in view while its options change. */
  readonly low?: boolean;
  readonly open: boolean;
  readonly onOpenChange: (open: boolean) => void;
  readonly children: ReactNode;
}

export function Sheet({ title, low = false, open, onOpenChange, children }: SheetProps) {
  return (
    <Drawer open={open} onOpenChange={onOpenChange}>
      <DrawerBackdrop className={cx(low && "opacity-0!")} />
      <DrawerContent
        initialFocus="content"
        className={cx(
          "flex w-full flex-col rounded-t-[20px] border-t border-edge bg-shell text-ink outline-none",
          low ? "max-h-[52dvh] shadow-(--panel-shadow)" : "max-h-[86dvh]",
        )}
      >
        <div aria-hidden className="mx-auto mt-2 h-1 w-9 shrink-0 rounded-full bg-active" />
        <div className="flex shrink-0 items-center justify-between pt-1 pr-2 pl-5">
          <DrawerTitle className="text-[17px] font-semibold">{title}</DrawerTitle>
          <DrawerClose
            aria-label="Close"
            className="cap mt-1 mr-1 grid size-11 place-items-center rounded-full"
          >
            <X size={18} weight="bold" aria-hidden />
          </DrawerClose>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-4 pt-1 pb-[calc(20px+env(safe-area-inset-bottom))]">
          {children}
        </div>
      </DrawerContent>
    </Drawer>
  );
}
