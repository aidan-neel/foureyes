import {
  Button,
  Spinner,
  StatusNotice,
  Tabs,
  TabsContent,
  TabsList,
  TabsTrigger,
} from "@neel-ui/react";
import { lazy, type ReactNode, Suspense, useState } from "react";
import { getBenchmarks, getDefense, getPatches } from "./api/client";
import type { Patch } from "./api/schema";
import { BenchmarksPanel } from "./components/benchmarks-panel";
import { DatasetExplorer } from "./components/dataset-explorer";
import { SkeletonGrid } from "./components/media";
import { PatchGallery } from "./components/patch-gallery";
import { SimViewer } from "./components/sim-viewer";
import { TopBar, type View } from "./components/top-bar";
import { useHealth } from "./hooks/use-health";
import { type Resource, useResource } from "./hooks/use-resource";

const DefensePanel = lazy(async () => ({
  default: (await import("./components/defense-panel")).DefensePanel,
}));

const HERO_SUITES = ["suite_v4_dust2_fni", "suite_v3_epson_matte"] as const;

const loadPatches = async () => (await getPatches()).patches;

function defaultPatchId(patches: readonly Patch[]): string | null {
  for (const suite of HERO_SUITES) {
    const match = patches.find((patch) => patch.suite === suite && patch.backend !== "2d_eot");
    if (match) return match.id;
  }

  return patches[0]?.id ?? null;
}

interface LoadedProps<T> {
  readonly state: Resource<T>;
  readonly label: string;
  readonly onRetry: () => void;
  readonly children: (data: T) => ReactNode;
}

function Loaded<T>({ state, label, onRetry, children }: LoadedProps<T>) {
  if (state.status === "loading")
    return (
      <SkeletonGrid
        label={`Loading ${label}`}
        aspect="aspect-[3/4]"
        className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4"
      />
    );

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

function BenchmarksTab() {
  const { state, reload } = useResource(getBenchmarks);

  return (
    <Loaded state={state} label="Benchmarks" onRetry={() => void reload()}>
      {(benchmarks) => <BenchmarksPanel benchmarks={benchmarks} />}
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

function BenchView() {
  return (
    <Tabs defaultValue="benchmarks" variant="underline" className="flex flex-col gap-5">
      <TabsList aria-label="Benchmarks and dataset">
        <TabsTrigger value="benchmarks">Benchmarks</TabsTrigger>
        <TabsTrigger value="dataset">Dataset</TabsTrigger>
      </TabsList>
      <TabsContent value="benchmarks">
        <BenchmarksTab />
      </TabsContent>
      <TabsContent value="dataset">
        <DatasetExplorer />
      </TabsContent>
    </Tabs>
  );
}

export function App() {
  const { health, offline, refresh } = useHealth();
  const patches = useResource(loadPatches);
  const [view, setView] = useState<View>("patches");
  const [visited, setVisited] = useState<ReadonlySet<View>>(() => new Set(["patches"]));
  const [simPatchId, setSimPatchId] = useState<string | null>(null);
  const patchList = patches.state.status === "ready" ? patches.state.data : [];
  const activePatchId = simPatchId ?? defaultPatchId(patchList);

  const show = (next: View) => {
    setView(next);
    setVisited((current) => (current.has(next) ? current : new Set([...current, next])));
  };

  const simulate = (patchId: string) => {
    setSimPatchId(patchId);
    show("sim");
  };

  return (
    <div className="flex min-h-dvh flex-col bg-canvas text-fg">
      <TopBar
        view={view}
        onViewChange={show}
        health={health}
        offline={offline}
        onHealthChange={refresh}
      />
      <main className="mx-auto flex w-full max-w-[1320px] flex-col gap-6 px-4 py-6 sm:px-8">
        <div hidden={view !== "patches"}>
          <Loaded state={patches.state} label="Patches" onRetry={() => void patches.reload()}>
            {(list) => <PatchGallery patches={list} onSimulate={simulate} />}
          </Loaded>
        </div>
        {visited.has("sim") ? (
          <div hidden={view !== "sim"}>
            <Loaded state={patches.state} label="Patches" onRetry={() => void patches.reload()}>
              {(list) => (
                <SimViewer
                  patches={list}
                  patchId={activePatchId}
                  onPatchChange={setSimPatchId}
                  offline={offline}
                />
              )}
            </Loaded>
          </div>
        ) : null}
        {visited.has("bench") ? (
          <div hidden={view !== "bench"}>
            <BenchView />
          </div>
        ) : null}
        {visited.has("defense") ? (
          <div hidden={view !== "defense"}>
            <DefenseTab />
          </div>
        ) : null}
      </main>
    </div>
  );
}
