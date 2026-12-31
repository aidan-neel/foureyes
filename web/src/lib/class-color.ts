/** Orange is the patch and green is Foureyes, so classes stay off both. The label names the class. */
export const classColor = (name: string) =>
  name === "person" ? "var(--mark-person)" : "var(--mark-object)";
