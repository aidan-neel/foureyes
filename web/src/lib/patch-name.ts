/** Run folders read like `fni_v6/ink_40`. People need `V6 ink 40`. */
export function patchName(raw: string) {
  const words = raw
    .replace(/^(fni|fpi)[_/]/, "")
    .replace(/\/final$/, "")
    .replaceAll(/[_/]+/g, " ")
    .replaceAll(/\b(fni|fpi)\b ?/g, "")
    .trim();
  return words ? words.charAt(0).toUpperCase() + words.slice(1) : raw;
}
