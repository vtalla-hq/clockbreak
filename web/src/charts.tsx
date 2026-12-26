import { useId, useState } from "react";
import { type Comparison, REGIONS, type RegionId } from "./api";

export interface Line {
  name: string;
  tone: "main" | "other";
  points: { hour: number; value: number }[]; // in time order; a clock-change day repeats or skips an hour
}
export interface Panel {
  region: RegionId;
  note?: string;
  lines: Line[];
}

const W = 320;
const H = 170;
const LEFT = 44;
const RIGHT = 10;
const TOP = 10;
const BOTTOM = 24;

const clock = (hour: number) => `${String(hour).padStart(2, "0")}:00`;

function niceTicks(lo: number, hi: number): number[] {
  const raw = (hi - lo) / 3 || 1;
  const size = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * size).find((s) => s >= raw)!;
  const first = Math.floor(lo / step);
  const count = Math.ceil(hi / step) - first;
  return Array.from({ length: count + 1 }, (_, i) => (first + i) * step);
}

/** One small line chart per region, always all three, read together with one slider. */
export function HourPanels(props: {
  label: string;
  panels: Panel[];
  unit: string;
  digits: number;
  sharedScale?: boolean; // for errors, which can be compared; demand levels can't
}) {
  const { label, panels, unit, digits, sharedScale } = props;
  const [step, setStep] = useState(18);
  const id = useId();
  const show = (value: number) => value.toLocaleString("en-CA", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const all = panels.flatMap((p) => p.lines.flatMap((l) => l.points.map((q) => q.value)));
  const at = (region: RegionId) =>
    panels.find((p) => p.region === region)?.lines.flatMap((l) => (l.points[step] ? [{ ...l, ...l.points[step] }] : [])) ?? [];
  const hour = panels.flatMap((p) => p.lines).find((l) => l.points[step])?.points[step]?.hour ?? step;
  const spoken = REGIONS.map((r) => `${r.name}: ${at(r.id).map((l) => `${l.name} ${show(l.value)} ${unit}`).join(", ") || "no data"}`);
  const names = panels[0]?.lines ?? [];

  return (
    <div className="chart">
      {names.length > 1 && (
        <ul className="legend">
          {names.map((l) => (
            <li key={l.name}>
              <span className={`key ${l.tone}`} aria-hidden="true" />
              {l.name}
            </li>
          ))}
        </ul>
      )}
      <div className="panels">
        {REGIONS.map((r) => {
          const panel = panels.find((p) => p.region === r.id);
          return (
            <section className="panel" key={r.id} aria-label={`${label}, ${r.name}`}>
              <h3>{r.name}</h3>
              {panel?.note && <p className="note">{panel.note}</p>}
              {panel ? (
                <>
                  <Plot panel={panel} values={sharedScale ? all : undefined} zero={sharedScale} step={step} onStep={setStep} />
                  <p className="readout" aria-hidden="true">
                    {clock(at(r.id)[0]?.hour ?? hour)}{" "}
                    {at(r.id).map((l) => (
                      <span key={l.name}>
                        <span className={`key ${l.tone}`} />
                        {show(l.value)} {unit}
                      </span>
                    ))}
                  </p>
                </>
              ) : (
                <p className="empty">Nothing yet</p>
              )}
            </section>
          );
        })}
      </div>
      <label className="slider" htmlFor={id}>
        <span>Hour, local time</span>
        <input
          id={id}
          type="range"
          min={0}
          max={23}
          value={step}
          onChange={(e) => setStep(Number(e.target.value))}
          aria-valuetext={`${clock(hour)}. ${spoken.join(". ")}`}
        />
        <output htmlFor={id}>{clock(hour)}</output>
      </label>
      <details>
        <summary>Show the numbers</summary>
        <div className="scroll" tabIndex={0} role="region" aria-label={`${label}, table`}>
          <table>
            <thead>
              <tr>
                <th scope="col">Hour</th>
                {REGIONS.flatMap((r) => names.map((l) => <th scope="col" key={r.id + l.name}>{`${r.name}, ${l.name} (${unit})`}</th>))}
              </tr>
            </thead>
            <tbody>
              {Array.from({ length: 24 }, (_, i) => (
                <tr key={i}>
                  <th scope="row">{clock(panels[0]?.lines[0]?.points[i]?.hour ?? i)}</th>
                  {REGIONS.flatMap((r) =>
                    names.map((l) => {
                      const line = panels.find((p) => p.region === r.id)?.lines.find((x) => x.name === l.name);
                      const point = line?.points[i];
                      return <td key={r.id + l.name}>{point ? show(point.value) : "–"}</td>;
                    }),
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

function Plot(props: { panel: Panel; values?: number[]; zero?: boolean; step: number; onStep: (step: number) => void }) {
  const { panel, zero, step, onStep } = props;
  const values = props.values ?? panel.lines.flatMap((l) => l.points.map((p) => p.value));
  const ticks = niceTicks(zero ? 0 : Math.min(...values), Math.max(...values));
  const [lo, hi] = [ticks[0]!, ticks[ticks.length - 1]!];
  const x = (i: number) => LEFT + (i / 23) * (W - LEFT - RIGHT);
  const y = (v: number) => TOP + (1 - (v - lo) / (hi - lo)) * (H - TOP - BOTTOM);
  const point = (e: React.PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const i = Math.round((((e.clientX - box.left) / box.width) * W - LEFT) / ((W - LEFT - RIGHT) / 23));
    onStep(Math.min(23, Math.max(0, i)));
  };
  return (
    <svg viewBox={`0 0 ${W} ${H}`} aria-hidden="true" onPointerMove={point} onPointerDown={point}>
      {ticks.map((t) => (
        <g key={t}>
          <line className="grid" x1={LEFT} x2={W - RIGHT} y1={y(t)} y2={y(t)} />
          <text x={LEFT - 6} y={y(t) + 4} textAnchor="end">
            {t.toLocaleString("en-CA", { maximumFractionDigits: 2 })}
          </text>
        </g>
      ))}
      {[0, 6, 12, 18, 23].map((i) => (
        <text key={i} x={x(i)} y={H - 6} textAnchor="middle">
          {String(panel.lines[0]?.points[i]?.hour ?? i).padStart(2, "0")}
        </text>
      ))}
      <line className="cursor" x1={x(step)} x2={x(step)} y1={TOP} y2={H - BOTTOM} />
      {[...panel.lines].reverse().map((l) => (
        <g key={l.name} className={l.tone}>
          <polyline className="line" points={l.points.map((p, i) => `${x(i)},${y(p.value)}`).join(" ")} />
          {l.points[step] && <circle className="dot" cx={x(step)} cy={y(l.points[step].value)} r={4.5} />}
        </g>
      ))}
    </svg>
  );
}

const signed = (v: number) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(2)}`;

/** Error before and after the clock change: one row per region in a single chart, so Ontario can't be cut off. */
export function BeforeAfter({ data }: { data: Comparison }) {
  const top = Math.max(...data.regions.flatMap((r) => [r.mape_before, r.mape_after]));
  const ticks = niceTicks(0, top);
  const max = ticks[ticks.length - 1]!;
  const at = (v: number) => `${(v / max) * 100}%`;
  return (
    <div className="chart">
      <ul className="legend">
        <li>
          <span className="key ring other" aria-hidden="true" />
          Four weeks before
        </li>
        <li>
          <span className="key ring main" aria-hidden="true" />
          Four weeks after
        </li>
      </ul>
      <ul className="dumbbells">
        {REGIONS.map(({ id, name }) => {
          const r = data.regions.find((q) => q.region === id);
          if (!r) return <li key={id}>{name}: nothing yet</li>;
          return (
            <li key={id}>
              <span className="who">{name}</span>
              <span className="track" aria-hidden="true">
                {ticks.map((t) => (
                  <i className="tick" key={t} style={{ left: at(t) }} />
                ))}
                <i
                  className="bar"
                  style={{ left: at(Math.min(r.mape_before, r.mape_after)), width: at(Math.abs(r.jump)) }}
                />
                <i className="ball other" style={{ left: at(r.mape_before) }} />
                <i className="ball main" style={{ left: at(r.mape_after) }} />
              </span>
              <span className="numbers">
                {r.mape_before.toFixed(2)}% before, {r.mape_after.toFixed(2)}% after
                <br />
                <b>{signed(r.jump)} points</b> [{signed(r.jump_lo)}, {signed(r.jump_hi)}]
                {r.jump_minus_ontario !== undefined && (
                  <>
                    <br />
                    {signed(r.jump_minus_ontario)} beyond Ontario [{signed(r.jump_minus_ontario_lo!)},{" "}
                    {signed(r.jump_minus_ontario_hi!)}]
                  </>
                )}
              </span>
            </li>
          );
        })}
        <li className="axis" aria-hidden="true">
          <span />
          <span className="track">
            {ticks.map((t) => (
              <i key={t} style={{ left: at(t) }}>
                {t.toLocaleString("en-CA", { maximumFractionDigits: 2 })}%
              </i>
            ))}
          </span>
        </li>
      </ul>
    </div>
  );
}
