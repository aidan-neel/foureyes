import { X } from "@phosphor-icons/react";
import {
  Drawer,
  DrawerBackdrop,
  DrawerClose,
  DrawerContent,
  DrawerTitle,
} from "@ui-sdk/react/drawer";
import type { ReactNode } from "react";

interface SheetProps {
  readonly title: string;
  readonly open: boolean;
  readonly onOpenChange: (open: boolean) => void;
  readonly children: ReactNode;
}

export function Sheet({ title, open, onOpenChange, children }: SheetProps) {
  return (
    <Drawer open={open} onOpenChange={onOpenChange}>
      <DrawerBackdrop />
      <DrawerContent
        initialFocus="content"
        className="flex max-h-[86dvh] w-full flex-col rounded-t-[20px] bg-shell text-ink outline-none"
      >
        <div aria-hidden className="mx-auto mt-2 h-1 w-9 shrink-0 rounded-full bg-active" />
        <div className="flex shrink-0 items-center justify-between pt-1 pr-2 pl-5">
          <DrawerTitle className="text-[17px] font-semibold">{title}</DrawerTitle>
          <DrawerClose
            aria-label="Close"
            className="grid size-11 place-items-center rounded-full text-dim active:text-ink"
          >
            <X size={18} weight="bold" aria-hidden />
          </DrawerClose>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-5 pb-[calc(20px+env(safe-area-inset-bottom))]">
          {children}
        </div>
      </DrawerContent>
    </Drawer>
  );
}
