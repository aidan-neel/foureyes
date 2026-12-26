import { Button, Spinner, StatusNotice } from "@neel-ui/react";
import { lazy, type ReactNode, Suspense, useState } from "react";
import {
  detectStudio3DFrame,
  getDefense,
  getPhotorealCatalog,
  getStudio3DCatalog,
  pathtraceStudio3D,
} from "./api/client";
import { TesterView } from "./components/tester/tester-view";
import { TopBar, type View } from "./components/top-bar";
import { useHealth } from "./hooks/use-health";
import { type Resource, useResource } from "./hooks/use-resource";

const StudioBundle = lazy(async () => {
  const [{ StudioView }, { createStudioEngine }] = await Promise.all([
    import("./components/studio3d/studio-view"),
    import("./components/studio3d/engine/scene-controller"),
  ]);
  return {
    default: function ConnectedStudioView(
      props: Omit<
        Parameters<typeof StudioView>[0],
        "onDetectFrame" | "onPathTrace" | "createEngine"
      >,
    ) {
      return (
        <StudioView
          {...props}
          onDetectFrame={detectStudio3DFrame}
          onPathTrace={pathtraceStudio3D}
          createEngine={createStudioEngine}
        />
      );
    },
  };
});

const DefensePanel = lazy(async () => ({
  default: (await import("./components/defense-panel")).DefensePanel,
}));

const WebcamDefensePanel = lazy(async () => ({
  default: (await import("./components/webcam-defense-panel")).WebcamDefensePanel,
}));

interface LoadedProps<T> {
  readonly state: Resource<T>;
  readonly label: string;
  readonly onRetry: () => void;
  readonly children: (data: T) => ReactNode;
}

function Loaded<T>({ state, label, onRetry, children }: LoadedProps<T>) {
  if (state.status === "loading") {
    return (
      <div className="grid min-h-64 place-items-center">
        <Spinner size="md" label={`Loading ${label}`} />
      </div>
    );
  }

  if (state.status === "error") {
    return (
      <StatusNotice
        tone="danger"
        title={`${label} did not load`}
        description={state.message}
        action={<Button onClick={onRetry}>Retry</Button>}
      />
    );
  }

  return children(state.data);
}

function PhotorealTab() {
  const { state, reload } = useResource(getPhotorealCatalog);

  return (
    <Loaded state={state} label="Photoreal catalog" onRetry={() => void reload()}>
      {(catalog) => <TesterView catalog={catalog} />}
    </Loaded>
  );
}

async function getStudioBundle() {
  const [catalog, studioCatalog] = await Promise.all([getPhotorealCatalog(), getStudio3DCatalog()]);
  return { catalog, studioCatalog };
}

function Studio3DTab() {
  const { state, reload } = useResource(getStudioBundle);

  return (
    <Loaded state={state} label="3D Studio" onRetry={() => void reload()}>
      {({ catalog, studioCatalog }) => (
        <Suspense
          fallback={
            <div className="grid h-full min-h-64 place-items-center">
              <Spinner size="md" label="Loading 3D Studio" />
            </div>
          }
        >
          <StudioBundle catalog={catalog} studioCatalog={studioCatalog} />
        </Suspense>
      )}
    </Loaded>
  );
}

function DefenseTab() {
  const { state, reload } = useResource(getDefense);

  return (
    <Loaded state={state} label="Defense" onRetry={() => void reload()}>
      {(defense) => (
        <Suspense fallback={<Spinner size="md" label="Loading Defense" />}>
          <DefensePanel defense={defense} />
        </Suspense>
      )}
    </Loaded>
  );
}

export function App() {
  const { health, offline } = useHealth();
  const [view, setView] = useState<View>("photoreal");
  const [visited, setVisited] = useState<ReadonlySet<View>>(() => new Set(["photoreal"]));

  const show = (next: View) => {
    setView(next);
    setVisited((current) => (current.has(next) ? current : new Set([...current, next])));
  };

  return (
    <div
      className={
        view === "studio3d"
          ? "flex h-dvh flex-col overflow-hidden bg-canvas text-fg"
          : "flex min-h-dvh flex-col bg-canvas text-fg"
      }
    >
      <TopBar view={view} onViewChange={show} health={health} offline={offline} />
      {visited.has("studio3d") ? (
        <div hidden={view !== "studio3d"} className="min-h-0 w-full flex-1 overflow-hidden">
          <Studio3DTab />
        </div>
      ) : null}
      <main
        hidden={view === "studio3d"}
        className="mx-auto flex w-full max-w-[1440px] flex-col gap-6 px-4 py-6 sm:px-8"
      >
        <div hidden={view !== "photoreal"}>
          <PhotorealTab />
        </div>
        {visited.has("defense") ? (
          <div hidden={view !== "defense"}>
            <DefenseTab />
          </div>
        ) : null}
        {visited.has("webcam") ? (
          <div hidden={view !== "webcam"}>
            <Suspense fallback={<Spinner size="md" label="Loading Live Webcam" />}>
              <WebcamDefensePanel />
            </Suspense>
          </div>
        ) : null}
      </main>
    </div>
  );
}
