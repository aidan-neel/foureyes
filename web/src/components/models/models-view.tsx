import { useState } from "react";
import { getDefense, getLiveDefenseStatus } from "../../api/client";
import type { DefenseRun, LiveDefenseStatus } from "../../api/schema";
import { useResource } from "../../hooks/use-resource";
import { formatSigned } from "../../lib/format";
import { useIsPhone } from "../../lib/use-media";
import { ThemeButton } from "../shell";
import { Section } from "../ui/fields";
import { Sheet } from "../ui/sheet";
import { Loaded } from "../ui/status";
import { DataTable } from "../ui/table";
import { DefenseReport } from "./defense-report";
import { FileList } from "./file-list";
import { modelVersions } from "./versions";

interface ModelsProps {
  readonly status: LiveDefenseStatus;
  readonly run: DefenseRun | null;
}

function Models({ status, run }: ModelsProps) {
  const isPhone = useIsPhone();
  const versions = modelVersions(status);
  const [chosen, setChosen] = useState(status.default_version ?? versions[0]?.id ?? "");
  const [open, setOpen] = useState(false);
  const version = versions.find((item) => item.id === chosen) ?? versions[0];
  const name = (id: string, note: string) => (
    <>
      {id}
      <span className="ml-2 font-normal text-dim">{note}</span>
    </>
  );

  return (
    <div className="flex h-full">
      <section
        aria-label="Models"
        className="flex min-w-0 flex-1 flex-col gap-3 overflow-y-auto p-4 max-md:px-5 max-md:pt-0"
      >
        <header className="flex h-8 shrink-0 items-center justify-between max-md:-mr-3 max-md:h-13">
          <h1 className="text-title font-semibold max-md:text-[17px]">Models</h1>
          <ThemeButton className="md:hidden" />
        </header>
        <DataTable
          label="Versions"
          head={
            isPhone ? ["Version", "Frozen"] : ["Version", "Frozen", "1% limit", "5% limit", "Files"]
          }
          rows={versions.map(({ id, note, frozen, info, files }) => ({
            key: id,
            selected: !isPhone && id === version?.id,
            onSelect: () => {
              setChosen(id);
              setOpen(true);
            },
            cells: isPhone
              ? [name(id, note), frozen]
              : [
                  name(id, note),
                  frozen,
                  formatSigned(info.thr_at_1, 2),
                  formatSigned(info.thr_at_5, 2),
                  files.length,
                ],
          }))}
        />
        {run ? <DefenseReport run={run} /> : null}
      </section>
      {isPhone ? (
        <Sheet title={version?.name ?? ""} open={open} onOpenChange={setOpen}>
          <FileList files={version?.files ?? []} />
        </Sheet>
      ) : (
        <aside
          aria-label="Files"
          className="w-[304px] shrink-0 overflow-y-auto p-4 shadow-[-0.5px_0_0_var(--line)] max-lg:w-[272px]"
        >
          <Section title={`${version?.name ?? ""} files`}>
            <div key={version?.id} className="fade-in">
              <FileList files={version?.files ?? []} />
            </div>
          </Section>
        </aside>
      )}
    </div>
  );
}

const loadModels = async () => {
  const [status, defense] = await Promise.all([getLiveDefenseStatus(), getDefense()]);
  return { status, run: defense.runs.at(-1) ?? null };
};

export function ModelsView() {
  const { state, reload } = useResource(loadModels);
  return (
    <Loaded state={state} label="models" onRetry={() => void reload()}>
      {({ status, run }) => <Models status={status} run={run} />}
    </Loaded>
  );
}
