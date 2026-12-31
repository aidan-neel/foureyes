import type { Icon } from "@phosphor-icons/react";
import { Tooltip, TooltipContent, TooltipShortcut, TooltipTrigger } from "@ui-sdk/react/tooltip";
import type { ComponentProps } from "react";
import { cx } from "../../lib/cx";

const shape =
  "inline-flex h-7 shrink-0 items-center justify-center gap-1.5 rounded-md px-2.5 text-body whitespace-nowrap touch:h-11 touch:rounded-[10px] touch:px-4 touch:text-[15px]";

const variants = {
  key: "key font-medium",
  quiet: "cap",
} as const;

export const buttonClass = (variant: keyof typeof variants, className?: string) =>
  cx(shape, variants[variant], className);

interface ButtonProps extends ComponentProps<"button"> {
  readonly variant?: keyof typeof variants;
}

export function Button({ variant = "quiet", className, ...props }: ButtonProps) {
  return <button type="button" className={buttonClass(variant, className)} {...props} />;
}

interface IconButtonProps
  extends Pick<
    ComponentProps<"button">,
    "aria-pressed" | "aria-expanded" | "className" | "disabled" | "onClick"
  > {
  readonly icon: Icon;
  readonly look?: "cap" | "ghost";
  readonly label: string;
  readonly keys?: string;
  readonly side?: "top" | "bottom" | "left" | "right";
  readonly weight?: "regular" | "fill" | "bold";
  readonly glyphClass?: string;
}

export function IconButton({
  icon: Glyph,
  look = "ghost",
  label,
  keys,
  side = "bottom",
  weight = "regular",
  glyphClass,
  className,
  disabled = false,
  onClick,
  ...props
}: IconButtonProps) {
  return (
    <Tooltip {...(keys ? { shortcut: keys } : {})}>
      <TooltipTrigger
        aria-label={label}
        aria-disabled={disabled}
        onClick={disabled ? undefined : onClick}
        className={cx(
          "grid size-7 shrink-0 place-items-center rounded-md aria-disabled:opacity-45 touch:size-11 touch:rounded-[10px]",
          look,
          className,
        )}
        {...props}
      >
        <Glyph weight={weight} aria-hidden className={cx("size-4 touch:size-[22px]", glyphClass)} />
      </TooltipTrigger>
      <TooltipContent
        side={side}
        sideOffset={6}
        className="flex h-6 items-center gap-2 rounded-md bg-raised px-2 text-small text-ink shadow-(--panel-shadow) pointer-coarse:hidden"
      >
        {label}
        {keys ? <TooltipShortcut className="text-dim" /> : null}
      </TooltipContent>
    </Tooltip>
  );
}
