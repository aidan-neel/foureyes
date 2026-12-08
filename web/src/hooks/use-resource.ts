import { useCallback, useEffect, useState } from "react";

export type Resource<T> =
  | { readonly status: "loading" }
  | { readonly status: "error"; readonly message: string }
  | { readonly status: "ready"; readonly data: T };

export const errorMessage = (cause: unknown) =>
  cause instanceof Error ? cause.message : String(cause);

export function useResource<T>(load: () => Promise<T>) {
  const [state, setState] = useState<Resource<T>>({ status: "loading" });

  const reload = useCallback(async () => {
    setState({ status: "loading" });

    try {
      setState({ status: "ready", data: await load() });
    } catch (cause) {
      setState({ status: "error", message: errorMessage(cause) });
    }
  }, [load]);

  useEffect(() => {
    void reload();
  }, [reload]);

  return { state, reload };
}
