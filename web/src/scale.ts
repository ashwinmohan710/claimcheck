export type Label = "SUPPORT" | "CONTRADICT" | "NOINFO";

export interface Paper {
  id: number;
  title: string;
  sentences: string[];
  label: Label;
  supports: number;
  refutes: number;
  sentence: number | null;
}

export interface Result {
  claim: string;
  mode: string;
  papers: Paper[];
  verdict: Label;
  tilt: number;
  experts: Label | null;
}

export const MAX_ANGLE = 11;

/** Beam angle in degrees. Positive tips the right (supports) pan down. */
export function angle(tilt: number): number {
  return Math.max(-1, Math.min(1, tilt)) * MAX_ANGLE;
}

/** Where the two beam ends sit, given the pivot and half the beam length in pixels. */
export function ends(degrees: number, pivotX: number, pivotY: number, half: number) {
  const r = (degrees * Math.PI) / 180;
  const dx = half * Math.cos(r);
  const dy = half * Math.sin(r);
  return { left: { x: pivotX - dx, y: pivotY - dy }, right: { x: pivotX + dx, y: pivotY + dy } };
}

export function headline(r: Result): string {
  if (r.verdict === "NOINFO") return "These abstracts don't settle it";
  const strength = Math.abs(r.tilt) < 0.5 ? "Leans toward" : "Tips to";
  return `${strength} ${r.verdict === "SUPPORT" ? "supported" : "refuted"}`;
}

export const WORD: Record<Label, string> = { SUPPORT: "supported", CONTRADICT: "refuted", NOINFO: "not settled" };
