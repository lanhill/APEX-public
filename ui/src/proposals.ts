// The assistant's proposals: what a card offers to launch, and
// the assumptions an optimization draft was written under. Display only.

import type { ChatEvent, Proposal } from "./api";

/** Why card `n` can no longer be launched, by the service's own state; null while it can. */
export function closedBecause(proposals: Pick<Proposal, "n" | "state">[], n: number): string | null {
  const state = proposals.find((p) => p.n === n)?.state;
  if (state === "pending") return null;
  if (state === "launched") return "Nothing more was launched: this card was launched already.";
  if (state === "discarded") return "Nothing was launched: this card was discarded.";
  return "Nothing was launched: this card was closed because its draft changed. Launch from the draft's newer card, or ask the assistant for one.";
}

/** Whether a chat's event may open or close a card: a draft written, a card proposed, or a
 * tool's end (a refused revision opens its card again). */
export function changesCards(event: Pick<ChatEvent, "kind">): boolean {
  return ["draft", "draft_revised", "proposal", "tool_result"].includes(event.kind);
}

/** What a proposal launches: a run (a revised run's draft), an optimization or a study. */
export function launchKind(proposal: Pick<Proposal, "kind">): "run" | "optimization" | "study" {
  if (proposal.kind === "launch_run") return "run";
  if (proposal.kind === "launch_optimization") return "optimization";
  return "study";
}

/** Whether a proposal launches an optimization, not a study. */
export function launchesOptimization(proposal: Pick<Proposal, "kind">): boolean {
  return launchKind(proposal) === "optimization";
}

/**
 * The assumptions an optimization draft states in its header, one `# Assumed: ...` line each
 * (`services/optimization_draft.py`): the values the user did not give and should check.
 */
export function assumptionsOf(text: string): string[] {
  const found: string[] = [];
  for (const line of text.split("\n")) {
    const match = /^#\s*Assumed:\s*(.+?)\.?\s*$/.exec(line);
    if (match?.[1]) found.push(match[1]);
    // The header ends at the first line that is not a comment.
    else if (line.trim() && !line.trimStart().startsWith("#")) break;
  }
  return found;
}

/**
 * How a proposed study's arms are not like for like, as the service computed it (the
 * proposal's `data.unmatched`): budgets, a setting both arms take set differently, the case's
 * own settings changed. Shown on the card whatever the answer said (reported issues).
 */
export function unmatchedOf(proposal: Pick<Proposal, "data">): string[] {
  const listed = proposal.data?.unmatched;
  return Array.isArray(listed) ? listed.filter((item): item is string => typeof item === "string") : [];
}

/**
 * Each arm's simulator runs (one replicate) of a proposed comparison, as the service
 * computed them (the proposal's `data.arms`): shown on every comparison's card, so that a
 * budget difference between methods is seen before launching (the user's decision on
 * reported issues, 2026-11-02).
 */
export function armRunsOf(proposal: Pick<Proposal, "data">): [string, number][] {
  const arms = proposal.data?.arms;
  if (!arms || typeof arms !== "object" || Array.isArray(arms)) return [];
  return Object.entries(arms as Record<string, unknown>).filter(
    (entry): entry is [string, number] => typeof entry[1] === "number",
  );
}

/**
 * What may keep a proposed comparison from answering its question (the proposal's
 * `data.warnings`): too few replicates or iterations, plugins whose defaults differ besides
 * the requested change. Shown on the card; the user decides (reported issues, 2026-11-02).
 */
export function warningsOf(proposal: Pick<Proposal, "data">): string[] {
  const listed = proposal.data?.warnings;
  return Array.isArray(listed) ? listed.filter((item): item is string => typeof item === "string") : [];
}
