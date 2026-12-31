import { useEffect, useRef, useState } from "react";

/** Follows a value that changes with every frame at a pace that can be read. */
export function useCalm<T>(value: T, ms = 400): T {
  const latest = useRef(value);
  const [shown, setShown] = useState(value);
  latest.current = value;

  useEffect(() => {
    const timer = setInterval(() => setShown(() => latest.current), ms);
    return () => clearInterval(timer);
  }, [ms]);

  return shown;
}
