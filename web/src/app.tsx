import { lazy, Suspense, useEffect, useState } from "react";
import { LiveView } from "./components/live/live-view";
import { ModelsView } from "./components/models/models-view";
import { PhotoView } from "./components/photo/photo-view";
import { Shell } from "./components/shell";
import { Spinner } from "./components/ui/status";
import { useHealth } from "./hooks/use-health";
import { useView, type View } from "./lib/route";

const StudioView = lazy(async () => ({
  default: (await import("./components/studio3d/studio-view")).StudioView,
}));

const viewContent: Record<View, (active: boolean) => React.ReactNode> = {
  live: (active) => <LiveView active={active} />,
  photo: () => <PhotoView />,
  studio: () => (
    <Suspense
      fallback={
        <div className="grid h-full place-items-center">
          <Spinner label="Loading Studio" />
        </div>
      }
    >
      <StudioView />
    </Suspense>
  ),
  models: () => <ModelsView />,
};

/** A view stays mounted once opened, so a render or a scene is still there on return. */
export function App() {
  const view = useView();
  const health = useHealth();
  const [visited, setVisited] = useState<readonly View[]>([view]);

  useEffect(() => {
    setVisited((current) => (current.includes(view) ? current : [...current, view]));
  }, [view]);

  return (
    <Shell view={view} health={health}>
      {visited.map((id) => (
        <div key={id} hidden={id !== view} className="view-in h-full">
          {viewContent[id](id === view)}
        </div>
      ))}
    </Shell>
  );
}
