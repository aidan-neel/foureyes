import type { GalleryGroup, GalleryPatch, Objective } from "../../api/photoreal-schema";

export type ObjectiveFilter = "all" | Objective;
export type GroupFilter = "all" | GalleryGroup;

export interface GalleryFilter {
  readonly objective: ObjectiveFilter;
  readonly group: GroupFilter;
  readonly query: string;
}

export const GROUP_TITLES: Record<GalleryGroup, string> = {
  photoreal: "Photoreal",
  fresh: "Fresh attacks",
  earlier: "Earlier (not trained for photoreal)",
};

const searchText = (patch: GalleryPatch) =>
  `${patch.name} ${patch.target_class} ${patch.target_class.replaceAll("_", " ")}`.toLowerCase();

export function filterPatches(patches: readonly GalleryPatch[], filter: GalleryFilter) {
  const terms = filter.query.toLowerCase().split(/\s+/).filter(Boolean);

  return patches.filter((patch) => {
    if (filter.objective !== "all" && patch.render_objective !== filter.objective) return false;
    if (filter.group !== "all" && patch.group !== filter.group) return false;

    const text = searchText(patch);
    return terms.every((term) => text.includes(term));
  });
}

export function groupPatches(patches: readonly GalleryPatch[]) {
  const groups = new Map<GalleryGroup, GalleryPatch[]>();

  for (const patch of patches) {
    const members = groups.get(patch.group) ?? [];
    members.push(patch);
    groups.set(patch.group, members);
  }

  return groups;
}
