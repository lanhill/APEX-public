// The Pareto fronts of a study's cells in one figure: two objectives as a scatter,
// three or more as parallel coordinates over the fronts' common range. An arm keeps its colour
// (and, after the palette's four, its own shape or dash) when others are hidden.

import { useState } from "react";

import { COLOURS, fmt, scale, SERIES } from "../chart";
import type { FrontGroup } from "../front";

const W = 640;
const H = 360;
const M = { top: 16, right: 18, bottom: 44, left: 64 };
const DASHES = [undefined, "6 4", "2 3", "8 3 2 3"];

interface Shown {
  arm: number;
  label: string;
  objectives: number[];
}

export function StudyFrontChart({ group }: { group: FrontGroup }) {
  const [hidden, setHidden] = useState<Set<number>>(new Set());
  const [hover, setHover] = useState<Shown | null>(null);
  const { arms, names } = group;
  const members: Shown[] = arms.flatMap((a, arm) =>
    hidden.has(arm) ? [] : a.objectives.map((objectives) => ({ arm, label: a.label, objectives })),
  );
  const toggle = (arm: number) => {
    const next = new Set(hidden);
    if (!next.delete(arm)) next.add(arm);
    setHidden(next);
    setHover(null);
  };
  const Chart = names.length === 2 ? Scatter : Parallel;
  return (
    <figure className="chart">
      <figcaption>
        The finished cells' feasible front members, all objectives minimised; an arm's replicates together
      </figcaption>
      {arms.length > 0 && <Chart all={arms.flatMap((a) => a.objectives)} members={members} names={names}
        hover={hover} onHover={setHover} />}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "4px 16px" }}>
        {arms.map((a, i) => (
          <button key={a.label} type="button" className="link" aria-pressed={!hidden.has(i)}
            style={{ opacity: hidden.has(i) ? 0.45 : 1 }} onClick={() => toggle(i)}
            title={hidden.has(i) ? "Show this arm" : "Hide this arm"}>
            <svg width="26" height="12" aria-hidden="true">
              {names.length === 2 ? <Mark arm={i} x={13} y={6} r={4} /> : (
                <line x1="1" x2="25" y1="6" y2="6" stroke={colour(i)} strokeWidth="2" strokeDasharray={dash(i)} />
              )}
            </svg>{" "}
            {a.label} ({a.objectives.length})
          </button>
        ))}
      </div>
      <p className="muted small">
        {hover
          ? `${hover.label}: ` + names.map((n, j) => `${n} ${fmt(hover.objectives[j], 4)}`).join(", ")
          : "Hover a member to read its objectives; click an arm to hide it."}
      </p>
      <details>
        <summary>The members as a table</summary>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Method</th>
                {names.map((n) => <th key={n}>{n}</th>)}
              </tr>
            </thead>
            <tbody>
              {members.map((m, i) => (
                <tr key={i}>
                  <td>{m.label}</td>
                  {names.map((n, j) => <td key={n} className="num">{fmt(m.objectives[j], 4)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      {group.infeasible.length > 0 && (
        <p className="note">No feasible member, so not drawn: {group.infeasible.join(", ")}</p>
      )}
    </figure>
  );
}

const colour = (arm: number) => SERIES[arm % SERIES.length];
const style = (arm: number) => Math.floor(arm / SERIES.length) % DASHES.length;
const dash = (arm: number) => DASHES[style(arm)];

function Mark({ arm, x, y, r }: { arm: number; x: number; y: number; r: number }) {
  const common = { fill: colour(arm), stroke: "var(--surface)", strokeWidth: 1 };
  switch (style(arm)) {
    case 1:
      return <rect x={x - r} y={y - r} width={2 * r} height={2 * r} {...common} />;
    case 2:
      return <path d={`M${x},${y - r * 1.2}L${x + r * 1.2},${y + r}L${x - r * 1.2},${y + r}Z`} {...common} />;
    case 3:
      return <path d={`M${x},${y - r * 1.3}L${x + r * 1.3},${y}L${x},${y + r * 1.3}L${x - r * 1.3},${y}Z`} {...common} />;
    default:
      return <circle cx={x} cy={y} r={r} {...common} />;
  }
}

interface ChartProps {
  /** Every arm's members, hidden ones too: the axes stay when an arm is hidden. */
  all: number[][];
  members: Shown[];
  names: string[];
  hover: Shown | null;
  onHover: (m: Shown | null) => void;
}

function same(a: Shown | null, b: Shown): boolean {
  return a !== null && a.arm === b.arm && a.objectives === b.objectives;
}

function Scatter({ all, members, names, hover, onHover }: ChartProps) {
  const x = scale(all.map((o) => o[0] ?? 0), M.left, W - M.right, false, 0.05);
  const y = scale(all.map((o) => o[1] ?? 0), H - M.bottom, M.top, false, 0.05);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Pareto fronts: ${names[1]} against ${names[0]}`}>
      {y.ticks.map((t) => (
        <g key={`y${t}`}>
          <line x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} stroke={COLOURS.grid} />
          <text x={M.left - 6} y={y(t)} dy="0.32em" textAnchor="end" className="tick">{fmt(t, 3)}</text>
        </g>
      ))}
      {x.ticks.map((t) => (
        <text key={`x${t}`} x={x(t)} y={H - M.bottom + 16} textAnchor="middle" className="tick">{fmt(t, 3)}</text>
      ))}
      <line x1={M.left} x2={W - M.right} y1={H - M.bottom} y2={H - M.bottom} stroke={COLOURS.baseline} />
      <text x={(M.left + W - M.right) / 2} y={H - 6} textAnchor="middle" className="axis-label">{names[0]}</text>
      <text x={14} y={(M.top + H - M.bottom) / 2} textAnchor="middle" className="axis-label"
        transform={`rotate(-90 14 ${(M.top + H - M.bottom) / 2})`}>{names[1]}</text>
      {members.map((m, i) => (
        <g key={i} onMouseEnter={() => onHover(m)} onMouseLeave={() => onHover(null)}>
          <circle cx={x(m.objectives[0] ?? 0)} cy={y(m.objectives[1] ?? 0)} r={9} fill="transparent" />
          <Mark arm={m.arm} x={x(m.objectives[0] ?? 0)} y={y(m.objectives[1] ?? 0)} r={same(hover, m) ? 6 : 4} />
        </g>
      ))}
    </svg>
  );
}

function Parallel({ all, members, names, hover, onHover }: ChartProps) {
  const lo = names.map((_, j) => Math.min(...all.map((o) => o[j] ?? 0)));
  const hi = names.map((_, j) => Math.max(...all.map((o) => o[j] ?? 0)));
  const step = (W - M.left - M.right) / Math.max(names.length - 1, 1);
  const at = (v: number, j: number) => {
    const span = (hi[j] ?? 0) - (lo[j] ?? 0);
    const part = span > 0 ? (v - (lo[j] ?? 0)) / span : 0.5;
    return `${M.left + j * step},${H - M.bottom - part * (H - M.top - M.bottom)}`;
  };
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Pareto fronts over ${names.join(", ")}`}>
      {names.map((n, j) => (
        <g key={n}>
          <line x1={M.left + j * step} x2={M.left + j * step} y1={M.top} y2={H - M.bottom} stroke={COLOURS.baseline} />
          <text x={M.left + j * step} y={H - M.bottom + 18} textAnchor="middle" className="axis-label">{n}</text>
        </g>
      ))}
      <text x={M.left - 8} y={M.top} dy="0.32em" textAnchor="end" className="tick">worst</text>
      <text x={M.left - 8} y={H - M.bottom} dy="0.32em" textAnchor="end" className="tick">best</text>
      {members.map((m, i) => (
        <path key={i} d={`M${m.objectives.map(at).join("L")}`} fill="none" stroke={colour(m.arm)}
          strokeDasharray={dash(m.arm)} strokeWidth={same(hover, m) ? 3 : 1.2}
          opacity={hover === null ? 0.6 : same(hover, m) ? 1 : 0.25}
          onMouseEnter={() => onHover(m)} onMouseLeave={() => onHover(null)} />
      ))}
    </svg>
  );
}
