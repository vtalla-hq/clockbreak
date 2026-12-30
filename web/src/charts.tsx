import { motion, useReducedMotion } from "motion/react";
import { useId, useRef, useState, useSyncExternalStore } from "react";
import { REGIONS, type RegionId } from "./api";

export interface RiseRow {
  year: number;
  BC: number;
  AB: number;
  ON_EX_NW: number;
  beyond: { BC: number; AB: number };
}

export interface RepairRow {
  model: string;
  region: string;
  method: string;
  days: number;
  helped: boolean;
  gain: number;
  min?: number;
  max?: number;
  lo?: number;
  hi?: number;
}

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

export function signed(v: number): string {
  const rounded = Number(v.toFixed(2));
  if (Object.is(rounded, -0) || rounded === 0) return "0.00";
  return `${rounded < 0 ? "−" : "+"}${Math.abs(rounded).toFixed(2)}`;
}

const PHONE = matchMedia("(max-width: 560px)");
const usePhone = () =>
  useSyncExternalStore(
    (changed) => {
      PHONE.addEventListener("change", changed);
      return () => PHONE.removeEventListener("change", changed);
    },
    () => PHONE.matches,
  );

const clock = (hour: number) => `${String(hour).padStart(2, "0")}:00`;

function niceTicks(lo: number, hi: number): number[] {
  const raw = (hi - lo) / 3 || 1;
  const size = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * size).find((s) => s >= raw)!;
  const first = Math.floor(lo / step);
  const count = Math.ceil(hi / step) - first;
  return Array.from({ length: count + 1 }, (_, i) => (first + i) * step);
}

// --- Main strip-chart: November 2026 rises against ten ordinary Novembers ---

const RISE_WIDE = 600;
const RISE_PHONE = 330; // about the real width in pixels, so text and dots keep their size
const RISE_H = 296;
const RISE_LEFT = 22;
const RISE_RIGHT = 22;
const RISE_TOP = 10;
const RISE_BOTTOM = 38;
const RISE_MIN = -2.2;
const RISE_MAX = 2.3;
const RISE_TICKS = [-2, -1, 0, 1, 2];
const RISE_MINOR = Array.from({ length: 18 }, (_, i) => -2 + i * 0.25);
const ROW_Y: Record<RegionId, number> = { BC: 58, AB: 144, ON_EX_NW: 230 };
const ROW_LABEL_Y: Record<RegionId, number> = { BC: 26, AB: 112, ON_EX_NW: 198 };
const ON_STACK_DY = [-10, -8, -6, -4, -2, 2, 4, 6, 8, 10];

function riseValue(row: RiseRow, region: RegionId, mode: "beyond" | "raw"): number {
  if (mode === "raw") return row[region];
  return region === "ON_EX_NW" ? 0 : row.beyond[region];
}

const riseScale = (width: number) => (v: number) =>
  RISE_LEFT + ((v - RISE_MIN) / (RISE_MAX - RISE_MIN)) * (width - RISE_LEFT - RISE_RIGHT);

function dodgeOffsets(rows: RiseRow[], region: RegionId, mode: "beyond" | "raw", riseX: (v: number) => number): Map<number, number> {
  const out = new Map<number, number>();
  const ordinary = rows.filter((r) => r.year < 2026);
  if (mode === "beyond" && region === "ON_EX_NW") {
    ordinary.forEach((r, i) => out.set(r.year, ON_STACK_DY[i] ?? 0));
    out.set(2026, 0);
    return out;
  }
  const now = rows.find((r) => r.year === 2026)!;
  const placed = [{ x: riseX(riseValue(now, region, mode)), y: 0, gap: 13 }];
  const candidates = [0, 11, 22, 33, -11, -22]; // down before up: the 2026 label is above
  for (const r of [...ordinary].sort((a, b) => riseValue(a, region, mode) - riseValue(b, region, mode))) {
    const x = riseX(riseValue(r, region, mode));
    let dy = 0;
    for (const c of candidates) {
      if (!placed.some((p) => Math.hypot(p.x - x, p.y - c) < p.gap)) {
        dy = c;
        break;
      }
    }
    placed.push({ x, y: dy, gap: 10.5 });
    out.set(r.year, dy);
  }
  out.set(2026, 0);
  return out;
}

export function RisesChart(props: { rises: RiseRow[]; ranges: { BC: number[]; AB: number[] } }) {
  const { rises, ranges } = props;
  const [mode, setMode] = useState<"beyond" | "raw">("beyond");
  const [selected, setSelected] = useState<{ region: RegionId; year: number } | null>(null);
  const [rowFocusYear, setRowFocusYear] = useState<Record<RegionId, number>>({ BC: 2026, AB: 2026, ON_EX_NW: 2026 });
  const dotRefs = useRef(new Map<string, SVGGElement>());
  const reduce = useReducedMotion();
  const width = usePhone() ? RISE_PHONE : RISE_WIDE;
  const riseX = riseScale(width);

  const years = rises.map((r) => r.year);
  const moveTransition = reduce ? { duration: 0 } : { duration: 0.36, ease: [0.23, 1, 0.32, 1] as const };
  const fadeTransition = reduce ? { duration: 0 } : { duration: 0.22, ease: [0.23, 1, 0.32, 1] as const };

  const shown = selected ?? { region: "BC" as RegionId, year: 2026 };
  const activeRow = rises.find((r) => r.year === shown.year) ?? rises[rises.length - 1]!;
  const activeRegion = REGIONS.find((r) => r.id === shown.region)!;
  const activeVal = riseValue(activeRow, shown.region, mode);
  const activeRange =
    mode === "beyond" && activeRow.year === 2026 && shown.region !== "ON_EX_NW" ? ranges[shown.region] : undefined;

  const readoutText = (() => {
    const base = `${activeRow.year}, ${activeRegion.name}: ${signed(activeVal)} points`;
    if (mode === "beyond") {
      if (shown.region === "ON_EX_NW") {
        return `${base} beyond Ontario (own rise ${signed(activeRow.ON_EX_NW)})`;
      }
      const rangePart = activeRange ? `rough 95% range ${signed(activeRange[0]!)} to ${signed(activeRange[1]!)}; ` : "";
      return `${base} beyond Ontario (${rangePart}${activeRegion.name} ${signed(activeRow[shown.region])}, Ontario ${signed(activeRow.ON_EX_NW)})`;
    }
    if (shown.region === "ON_EX_NW") {
      return `${base} (comparison region; 0.00 beyond Ontario)`;
    }
    return `${base} (${signed(activeRow.beyond[shown.region])} beyond Ontario)`;
  })();

  const pick = (region: RegionId, year: number, focusEl = false) => {
    setSelected({ region, year });
    setRowFocusYear((prev) => ({ ...prev, [region]: year }));
    if (focusEl) dotRefs.current.get(`${region}-${year}`)?.focus();
  };

  const onDotKeyDown = (e: React.KeyboardEvent, region: RegionId, year: number) => {
    const idx = years.indexOf(year);
    if (e.key === "ArrowRight" || e.key === "ArrowUp") {
      e.preventDefault();
      pick(region, years[(idx + 1) % years.length]!, true);
    } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
      e.preventDefault();
      pick(region, years[(idx - 1 + years.length) % years.length]!, true);
    } else if (e.key === "Home") {
      e.preventDefault();
      pick(region, years[0]!, true);
    } else if (e.key === "End") {
      e.preventDefault();
      pick(region, years[years.length - 1]!, true);
    }
  };

  return (
    <div className="rises-wrap">
      <div className="controls-bar">
        <div className="segmented" role="group" aria-label="Chart measure">
          <button type="button" aria-pressed={mode === "beyond"} onClick={() => setMode("beyond")}>
            Beyond Ontario
          </button>
          <button type="button" aria-pressed={mode === "raw"} onClick={() => setMode("raw")}>
            Rise in each region
          </button>
        </div>
        <ul className="legend" aria-label="Chart key">
          <li>
            <span className="swatch swatch-ordinary" aria-hidden="true" />
            Ten ordinary Novembers (2016–2025)
          </li>
          <li>
            <span className="swatch swatch-pen" aria-hidden="true" />
            2026
          </li>
          {mode === "beyond" && (
            <li>
              <span className="swatch swatch-whisker" aria-hidden="true" />
              2026 rough 95% range
            </li>
          )}
        </ul>
      </div>

      <p className="mode-note">
        {mode === "beyond"
          ? "Each dot is that region's error rise minus Ontario's rise in the same year, so Ontario gathers at zero."
          : "Each dot is that region's own error rise, before and after that year's November change date."}
      </p>

      <div className="strip-frame">
        <svg
          className="rises-svg"
          viewBox={`0 0 ${width} ${RISE_H}`}
          role="group"
          aria-label={`Rise in forecast error across BC, Alberta and Ontario, showing ${mode === "beyond" ? "Beyond Ontario" : "Rise in each region"}`}
        >
          {/* Strip-chart paper ruling: fine vertical and horizontal grid lines that ARE the coordinate grid */}
          <g aria-hidden="true">
            {RISE_MINOR.map((v) => (
              <line
                key={`vm-${v}`}
                className="grid-minor"
                x1={riseX(v)}
                x2={riseX(v)}
                y1={RISE_TOP}
                y2={RISE_H - RISE_BOTTOM}
              />
            ))}
            {Array.from({ length: 14 }, (_, i) => RISE_TOP + (i + 1) * 18).map((y) => (
              <line key={`hm-${y}`} className="grid-minor" x1={RISE_LEFT} x2={width - RISE_RIGHT} y1={y} y2={y} />
            ))}
            {RISE_TICKS.map((t) => (
              <g key={`vt-${t}`}>
                <line
                  className={t === 0 ? "grid-zero" : "grid-major"}
                  x1={riseX(t)}
                  x2={riseX(t)}
                  y1={RISE_TOP}
                  y2={RISE_H - RISE_BOTTOM}
                />
                <text className={t === 0 ? "axis-tick axis-zero" : "axis-tick"} x={riseX(t)} y={RISE_H - 18} textAnchor="middle">
                  {t === 0 ? "0" : t > 0 ? `+${t}` : `−${Math.abs(t)}`}
                </text>
              </g>
            ))}
            <line className="row-sep" x1={RISE_LEFT} x2={width - RISE_RIGHT} y1={96} y2={96} />
            <line className="row-sep" x1={RISE_LEFT} x2={width - RISE_RIGHT} y1={182} y2={182} />
            <line className="row-sep" x1={RISE_LEFT} x2={width - RISE_RIGHT} y1={RISE_H - RISE_BOTTOM} y2={RISE_H - RISE_BOTTOM} />
          </g>

          {REGIONS.map((region) => {
            const cy = ROW_Y[region.id];
            const offsets = dodgeOffsets(rises, region.id, mode, riseX);
            const row2026 = rises.find((r) => r.year === 2026)!;
            const v2026 = riseValue(row2026, region.id, mode);
            const x2026 = riseX(v2026);
            const above = rises
              .filter((r) => Math.abs(riseX(riseValue(r, region.id, mode)) - x2026) < 48)
              .map((r) => offsets.get(r.year) ?? 0);
            const labelY = cy - 17 + Math.min(0, ...above);
            const ci = region.id !== "ON_EX_NW" ? ranges[region.id] : undefined;

            return (
              <g key={region.id} role="region" aria-label={`${region.name}, eleven Novembers`}>
                <text className="region-heading svg-halo" x={RISE_LEFT + 6} y={ROW_LABEL_Y[region.id]}>
                  {region.name}
                </text>
                <line className="track-axis" x1={RISE_LEFT} x2={width - RISE_RIGHT} y1={cy} y2={cy} aria-hidden="true" />

                {ci && (
                  <motion.g
                    aria-hidden="true"
                    initial={false}
                    animate={{ opacity: mode === "beyond" ? 1 : 0 }}
                    transition={fadeTransition}
                  >
                    <line className="pen-whisker" x1={riseX(ci[0]!)} x2={riseX(ci[1]!)} y1={cy} y2={cy} />
                    <line className="pen-whisker" x1={riseX(ci[0]!)} x2={riseX(ci[0]!)} y1={cy - 5} y2={cy + 5} />
                    <line className="pen-whisker" x1={riseX(ci[1]!)} x2={riseX(ci[1]!)} y1={cy - 5} y2={cy + 5} />
                  </motion.g>
                )}

                {rises.map((row) => {
                  const is2026 = row.year === 2026;
                  const val = riseValue(row, region.id, mode);
                  const tx = riseX(val);
                  const ty = cy + (offsets.get(row.year) ?? 0);
                  const isSelected = selected?.region === region.id && selected?.year === row.year;
                  const isTabStop = rowFocusYear[region.id] === row.year;
                  const key = `${region.id}-${row.year}`;

                  return (
                    <motion.g
                      key={key}
                      ref={(el) => {
                        if (el) dotRefs.current.set(key, el);
                        else dotRefs.current.delete(key);
                      }}
                      className={`dot-node ${is2026 ? "is-2026" : "is-ordinary"} ${isSelected ? "is-selected" : ""}`}
                      initial={false}
                      animate={{ x: tx, y: ty }}
                      transition={moveTransition}
                      role="button"
                      tabIndex={isTabStop ? 0 : -1}
                      aria-label={`${row.year}, ${region.name}: ${signed(val)} points${mode === "beyond" ? " beyond Ontario" : ""}`}
                      onPointerMove={() => isSelected || pick(region.id, row.year)}
                      onFocus={() => pick(region.id, row.year)}
                      onClick={() => pick(region.id, row.year, true)}
                      onKeyDown={(e) => onDotKeyDown(e, region.id, row.year)}
                    >
                      <circle className="hit-circle" cx={0} cy={0} r={13} />
                      {isSelected && <circle className="select-ring" cx={0} cy={0} r={is2026 ? 10.5 : 8} />}
                      <circle className={is2026 ? "dot-2026" : "dot-ordinary"} cx={0} cy={0} r={is2026 ? 6.5 : 4.2} />
                    </motion.g>
                  );
                })}

                <motion.g aria-hidden="true" initial={false} animate={{ x: x2026, y: labelY }} transition={moveTransition}>
                  <text className="label-2026 svg-halo" x={0} y={0} textAnchor="middle">
                    2026: {signed(v2026)}
                  </text>
                </motion.g>
              </g>
            );
          })}
        </svg>
        <p className="axis-caption">Rise in forecast error, points</p>
      </div>

      <div className="readout-bar" role="status" aria-live="polite">
        <span className="readout-value">{readoutText}</span>
        <span className="readout-hint">Hover, tap, or use arrow keys on a row to inspect each year.</span>
      </div>

      <details>
        <summary>All eleven years (table)</summary>
        <div className="scroll" tabIndex={0} role="region" aria-label="Rise in forecast error by year">
          <table>
            <thead>
              <tr>
                <th scope="col">Year</th>
                <th scope="col" className="num">BC</th>
                <th scope="col" className="num">Alberta</th>
                <th scope="col" className="num">Ontario (control)</th>
                <th scope="col" className="num">BC beyond Ontario</th>
                <th scope="col" className="num">Alberta beyond Ontario</th>
              </tr>
            </thead>
            <tbody>
              {rises.map((r) => (
                <tr key={r.year} className={r.year === 2026 ? "row-2026" : undefined}>
                  <th scope="row">{r.year}</th>
                  <td className="num">{signed(r.BC)}</td>
                  <td className="num">{signed(r.AB)}</td>
                  <td className="num">{signed(r.ON_EX_NW)}</td>
                  <td className="num">{signed(r.beyond.BC)}</td>
                  <td className="num">{signed(r.beyond.AB)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

// --- Repair chart: ordinary-winter bars (and 95% range for shift_clock) vs 2026 gain ---

const REPAIR_METHODS: { id: string; label: string; note?: string }[] = [
  { id: "retrain", label: "Retrain" },
  { id: "reweight_recent", label: "Reweight recent days" },
  { id: "fine_tune_last_layer", label: "Fine-tune the last layer" },
  {
    id: "shift_clock",
    label: "Feed it the old clock",
    note: "95% range; shifting does nothing in ordinary winters or Ontario",
  },
];
const REPAIR_DAYS = [3, 7, 14, 28];

const MODEL_SCALES: Record<"lightgbm" | "scratch-net", { min: number; max: number; ticks: number[] }> = {
  lightgbm: { min: -0.55, max: 0.78, ticks: [-0.5, 0, 0.5] },
  "scratch-net": { min: -2.0, max: 0.85, ticks: [-2, -1, 0, 0.5] },
};

export function RepairsChart({ repairs }: { repairs: RepairRow[] }) {
  const [model, setModel] = useState<"lightgbm" | "scratch-net">("lightgbm");
  const rows = repairs.filter((r) => r.model === model);
  const [picked, setPicked] = useState<RepairRow | null>(null);

  const scale = MODEL_SCALES[model];
  const phone = usePhone();
  const labelled = scale.ticks.filter((t) => !(phone && model === "scratch-net" && t === 0.5)); // it would touch the 0
  const pctNum = (v: number) => 6 + ((v - scale.min) / (scale.max - scale.min)) * 88;
  const pct = (v: number) => `${pctNum(v)}%`;
  const pctSpan = (a: number, b: number) => `${Math.max(0.8, pctNum(b) - pctNum(a))}%`;
  const methods = REPAIR_METHODS.filter((m) => rows.some((r) => r.method === m.id));
  const active =
    picked && picked.model === model
      ? picked
      : rows.find((r) => r.region === "BC" && r.method === "retrain" && r.days === 3) ?? rows[0]!;

  // Cells are in reading order, three to a row, so up and down move by three.
  const moves: Record<string, number> = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: 3, ArrowUp: -3, Home: -1000, End: 1000 };
  const onCellKey = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    const move = moves[e.key];
    if (move === undefined) return;
    e.preventDefault();
    const cells = [...e.currentTarget.closest(".repair-grid")!.querySelectorAll<HTMLButtonElement>(".repair-cell")];
    const to = cells.indexOf(e.currentTarget) + move;
    if (Math.abs(move) < 1000 && !cells[to]) return;
    cells[Math.min(cells.length - 1, Math.max(0, to))]!.focus();
  };

  const describe = (row: RepairRow) => {
    const region = REGIONS.find((r) => r.id === row.region)?.name ?? row.region;
    const method = REPAIR_METHODS.find((m) => m.id === row.method)?.label ?? row.method;
    const span =
      row.lo !== undefined && row.hi !== undefined
        ? `95% range ${signed(row.lo)} to ${signed(row.hi)}`
        : `ordinary winters ${signed(row.min!)} to ${signed(row.max!)}`;
    const verdict = row.helped ? " (above all ten ordinary winters)" : "";
    return `${region}, ${method}, ${row.days} days: 2026 gain ${signed(row.gain)} points, ${span}${verdict}`;
  };

  return (
    <div className="repairs-wrap">
      <div className="controls-bar">
        <div className="segmented" role="group" aria-label="Repair model">
          <button
            type="button"
            aria-pressed={model === "lightgbm"}
            onClick={() => {
              setModel("lightgbm");
              setPicked(null);
            }}
          >
            LightGBM
          </button>
          <button
            type="button"
            aria-pressed={model === "scratch-net"}
            onClick={() => {
              setModel("scratch-net");
              setPicked(null);
            }}
          >
            PyTorch network
          </button>
        </div>
        <ul className="legend" aria-label="Repair chart key">
          <li>
            <span className="swatch swatch-bar" aria-hidden="true" />
            Ordinary winters (lowest to highest)
          </li>
          <li>
            <span className="swatch swatch-ci" aria-hidden="true" />
            95% range (old-clock repair)
          </li>
          <li>
            <span className="swatch swatch-pen" aria-hidden="true" />
            2026 gain
          </li>
          <li>
            <span className="swatch swatch-helped" aria-hidden="true" />
            Above all ten
          </li>
        </ul>
      </div>

      <div className="repair-grid" role="region" aria-label={`Repair gains for ${model === "lightgbm" ? "LightGBM" : "PyTorch network"}`}>
        <div className="repair-header">
          <span className="repair-days-head">Days</span>
          {REGIONS.map((r) => (
            <span className="repair-region-head" key={r.id}>
              {r.name}
            </span>
          ))}
        </div>

        {methods.map((method) => (
          <div className="repair-group" key={method.id}>
            <div className="repair-method-head">
              <strong>{method.label}</strong>
              {method.note && <span className="repair-method-note">{method.note}</span>}
            </div>
            {REPAIR_DAYS.map((days) => (
              <div className="repair-row" key={days}>
                <span className="repair-days" aria-label={`${days} days`}>
                  {days}d
                </span>
                {REGIONS.map((region) => {
                  const row = rows.find((r) => r.region === region.id && r.method === method.id && r.days === days);
                  if (!row) return <span key={region.id} />;
                  const isCi = row.lo !== undefined && row.hi !== undefined;
                  const isActive =
                    picked !== null &&
                    picked.region === row.region &&
                    picked.method === row.method &&
                    picked.days === row.days &&
                    picked.model === row.model;

                  return (
                    <button
                      type="button"
                      key={region.id}
                      className={`repair-cell ${isActive ? "is-active" : ""}`}
                      aria-label={describe(row)}
                      tabIndex={row === active ? 0 : -1}
                      onKeyDown={onCellKey}
                      onPointerMove={() => setPicked(row)}
                      onFocus={() => setPicked(row)}
                      onClick={() => setPicked(row)}
                    >
                      <span className="r-track" aria-hidden="true">
                        {scale.ticks.map((t) => (
                          <span key={t} className={t === 0 ? "r-tick r-tick-zero" : "r-tick"} style={{ left: pct(t) }} />
                        ))}
                        {isCi ? (
                          row.lo === 0 && row.hi === 0 ? (
                            <span className="r-ci-zero" style={{ left: pct(0) }} />
                          ) : (
                            <span className="r-ci" style={{ left: pct(row.lo!), width: pctSpan(row.lo!, row.hi!) }} />
                          )
                        ) : (
                          <span className="r-bar" style={{ left: pct(row.min!), width: pctSpan(row.min!, row.max!) }} />
                        )}
                        <span className={`r-dot ${row.helped ? "is-helped" : ""}`} style={{ left: pct(row.gain) }} />
                      </span>
                    </button>
                  );
                })}
              </div>
            ))}
          </div>
        ))}

        <div className="repair-axis-row" aria-hidden="true">
          <span />
          {REGIONS.map((r) => (
            <div className="repair-axis-col" key={r.id}>
              {labelled.map((t) => (
                <span key={t} style={{ left: pct(t) }}>
                  {t === 0 ? "0" : t > 0 ? `+${t}` : `−${Math.abs(t)}`}
                </span>
              ))}
            </div>
          ))}
        </div>
        <p className="axis-caption">Gain over doing nothing, points of MAPE (right is better)</p>
      </div>

      <div className="readout-bar" role="status" aria-live="polite">
        <span className="readout-value">{describe(active)}</span>
        <span className="readout-hint">Hover, tap, or use arrow keys to inspect each repair.</span>
      </div>

      <details>
        <summary>All repair numbers ({model === "lightgbm" ? "LightGBM" : "PyTorch network"})</summary>
        <div className="scroll" tabIndex={0} role="region" aria-label="Repair gains table">
          <table>
            <thead>
              <tr>
                <th scope="col">Region</th>
                <th scope="col">Repair</th>
                <th scope="col" className="num">Days</th>
                <th scope="col" className="num">2026 gain</th>
                <th scope="col">Comparison range</th>
              </tr>
            </thead>
            <tbody>
              {REGIONS.flatMap((reg) =>
                methods.flatMap((m) =>
                  REPAIR_DAYS.map((d) => {
                    const row = rows.find((r) => r.region === reg.id && r.method === m.id && r.days === d);
                    if (!row) return null;
                    const rangeLabel =
                      row.lo !== undefined && row.hi !== undefined
                        ? `95% range: ${signed(row.lo)} to ${signed(row.hi)}`
                        : `${signed(row.min!)} to ${signed(row.max!)}`;
                    return (
                      <tr key={`${reg.id}-${m.id}-${d}`} className={row.helped ? "row-helped" : undefined}>
                        <th scope="row">{reg.name}</th>
                        <td>{m.label}</td>
                        <td className="num">{d}</td>
                        <td className="num">
                          {signed(row.gain)}
                          {row.helped ? " (above all ten)" : ""}
                        </td>
                        <td>{rangeLabel}</td>
                      </tr>
                    );
                  }),
                ),
              )}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  );
}

// --- Daily preview hourly panels (used in the bottom invented-data demo section) ---

const W = 320;
const H = 170;
const LEFT = 44;
const RIGHT = 10;
const TOP = 10;
const BOTTOM = 24;

/** One small line chart per region, always all three, read together with one slider. */
export function HourPanels(props: {
  label: string;
  panels: Panel[];
  unit: string;
  digits: number;
}) {
  const { label, panels, unit, digits } = props;
  const [step, setStep] = useState(18);
  const id = useId();
  const show = (value: number) => value.toLocaleString("en-CA", { minimumFractionDigits: digits, maximumFractionDigits: digits });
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
              <h4>{r.name}</h4>
              {panel?.note && <p className="note">{panel.note}</p>}
              {panel ? (
                <>
                  <Plot panel={panel} step={step} onStep={setStep} />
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

function Plot(props: { panel: Panel; step: number; onStep: (step: number) => void }) {
  const { panel, step, onStep } = props;
  const values = panel.lines.flatMap((l) => l.points.map((p) => p.value));
  const ticks = niceTicks(Math.min(...values), Math.max(...values));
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
