import { useCallback, useEffect, useState } from "react";
import { getHealth } from "../api/client";
import type { Health } from "../api/schema";

const POLL_MS = 4000;

export interface HealthState {
  readonly health: Health | null;
  readonly offline: boolean;
  readonly refresh: () => Promise<void>;
}

export function useHealth(): HealthState {
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);

  const refresh = useCallback(async () => {
    try {
      setHealth(await getHealth());
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), POLL_MS);

    return () => window.clearInterval(timer);
  }, [refresh]);

  return { health, offline, refresh };
}
