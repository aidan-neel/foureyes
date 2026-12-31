import { type RefObject, useLayoutEffect, useState } from "react";

const NONE = { width: 0, height: 0 };

export function useSize(ref: RefObject<HTMLElement | null>) {
  const [size, setSize] = useState(NONE);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const measure = () => setSize({ width: element.clientWidth, height: element.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [ref]);
  return size;
}
