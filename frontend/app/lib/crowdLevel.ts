// Same cut-offs and words as crowd_label() in backend/model/inference.py. Change both together.
export type CrowdLevel = "Low" | "Moderate" | "High" | "Very High";

export function crowdLevel(score: number): { level: CrowdLevel; color: string } {
  if (score < 30) return { level: "Low", color: "#22C55E" };
  if (score < 55) return { level: "Moderate", color: "#FDE047" };
  if (score < 80) return { level: "High", color: "#F97316" };
  return { level: "Very High", color: "#EF4444" };
}
