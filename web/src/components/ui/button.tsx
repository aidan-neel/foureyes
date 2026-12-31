import type { Icon } from "@phosphor-icons/react";
import { Tooltip, TooltipContent, TooltipShortcut, TooltipTrigger } from "@ui-sdk/react/tooltip";
import type { ComponentProps } from "react";
import { cx } from "../../lib/cx";

const shape =
  "inline-flex h-8 shrink-0 items-center justify-center gap-1.5 rounded-lg px-3 text-body font-medium whitespace-nowrap max-md:h-11 max-md:rounded-xl max-md:px-4 max-md:text-[15px]";

const variants = {
  key: "key-button",
  quiet:
    "bg-field text-ink transition-[background-color,transform] duration-100 hover:bg-active active:scale-[0.985] disabled:opacity-45",
  plain:
    "text-soft transition-colors duration-100 hover:bg-field hover:text-ink disabled:opacity-45",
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
  readonly label: string;
  readonly keys?: string;
  readonly side?: "top" | "bottom" | "left" | "right";
  readonly weight?: "regular" | "fill" | "bold";
  readonly glyphClass?: string;
}

export function IconButton({
  icon: Glyph,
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
          "grid size-8 shrink-0 place-items-center rounded-lg text-dim transition-[background-color,color,transform] duration-100 hover:bg-field hover:text-ink active:scale-95 aria-pressed:bg-active aria-pressed:text-ink aria-disabled:opacity-40 max-md:size-11 max-md:rounded-xl",
          className,
        )}
        {...props}
      >
        <Glyph
          weight={weight}
          aria-hidden
          className={cx("size-4 max-md:size-[22px]", glyphClass)}
        />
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
