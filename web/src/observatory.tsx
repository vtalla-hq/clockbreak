import { motion, useReducedMotion } from "motion/react";
import { useState } from "react";
import { REGIONS, type RegionId } from "./api";
import { signed } from "./charts";
import type realChange from "./real-change.json";

export type ModelRow = (typeof realChange.models)[number];

// --- Solar vs. Wall-Clock 60-Min Phase Visualizer ---

const PV_W = 540;
const PV_H = 204;
const PV_L = 36;
const PV_R = 18;
const PV_T = 32;
const PV_B = 34;
const PV_PLOT_W = PV_W - PV_L - PV_R;
const PV_PLOT_H = PV_H - PV_T - PV_B;

// Representative November solar-elevation bell curve on a 24 h local clock axis.
const pvX = (hour: number) => PV_L + (hour / 24) * PV_PLOT_W;
const pvHourPx = PV_PLOT_W / 24;

function solarCurvePath(peakHour: number, halfSpan = 5.4): string {
  const pts: string[] = [];
  for (let i = 0; i <= 96; i++) {
    const h = (i / 96) * 24;
    const d = (h - peakHour) / halfSpan;
    const elev = Math.abs(d) < 1 ? Math.pow(Math.cos((d * Math.PI) / 2), 1.35) : 0;
    const y = PV_T + PV_PLOT_H - elev * (PV_PLOT_H - 14);
    pts.push(`${i === 0 ? "M" : "L"}${pvX(h).toFixed(1)},${y.toFixed(1)}`);
  }
  return pts.join(" ");
}

function solarAreaPath(peakHour: number, halfSpan = 5.4): string {
  const baseY = (PV_T + PV_PLOT_H).toFixed(1);
  return `${solarCurvePath(peakHour, halfSpan)} L${pvX(24).toFixed(1)},${baseY} L${pvX(0).toFixed(1)},${baseY} Z`;
}

// Curves share identical geometry so translating by +1 hour (+pvHourPx) shifts solar noon from 12:00 to 13:00.
const STANDARD_CURVE = solarCurvePath(12);
const STANDARD_AREA = solarAreaPath(12);

export function PhaseVisualizer() {
  const [regime, setRegime] = useState<"post" | "pre">("post");
  const reduce = useReducedMotion();
  const isPost = regime === "post";
  const shiftX = isPost ? pvHourPx : 0;
  const move = reduce ? { duration: 0 } : { duration: 0.26, ease: [0.23, 1, 0.32, 1] as const };
  const fade = reduce ? { duration: 0 } : { duration: 0.2, ease: [0.23, 1, 0.32, 1] as const };

  return (
    <div className="phase-card" aria-labelledby="phase-title">
      <div className="phase-head">
        <div>
          <h2 id="phase-title" className="phase-title">
            Solar vs. wall-clock phase geometry
          </h2>
          <p className="phase-sub">
            1 November 2026 physical regime split across the three grids
          </p>
        </div>
        <div className="segmented segmented-compact" role="group" aria-label="Clock regime view">
          <button type="button" aria-pressed={!isPost} onClick={() => setRegime("pre")}>
            Pre-change (all aligned)
          </button>
          <button type="button" aria-pressed={isPost} onClick={() => setRegime("post")}>
            Post-Nov 1 2026 (60m split)
          </button>
        </div>
      </div>

      <div className="phase-stage">
        <svg
          className="phase-svg"
          viewBox={`0 0 ${PV_W} ${PV_H}`}
          role="img"
          aria-label={
            isPost
              ? "Diagram showing Ontario on standard time with solar noon near 12:00 while BC and Alberta stay on daylight saving time, shifting solar elevation 60 minutes later on the wall clock."
              : "Diagram showing BC, Alberta and Ontario aligned on standard time before 2026, with solar noon near 12:00 on the wall clock."
          }
        >
          <defs>
            <clipPath id="pv-plot-clip">
              <rect x={PV_L} y={PV_T - 12} width={PV_PLOT_W} height={PV_PLOT_H + 14} />
            </clipPath>
          </defs>

          {/* Calibrated 24-hour clock grid */}
          <g aria-hidden="true">
            {[0, 3, 6, 9, 12, 15, 18, 21, 24].map((h) => (
              <line
                key={`g-${h}`}
                className={h % 6 === 0 ? "grid-major" : "grid-minor"}
                x1={pvX(h)}
                x2={pvX(h)}
                y1={PV_T}
                y2={PV_T + PV_PLOT_H}
              />
            ))}
            <line className="grid-zero" x1={PV_L} x2={PV_W - PV_R} y1={PV_T + PV_PLOT_H} y2={PV_T + PV_PLOT_H} />
            {[0, 6, 12, 18, 24].map((h) => (
              <text key={`t-${h}`} className="axis-tick" x={pvX(h)} y={PV_H - 12} textAnchor="middle">
                {`${String(h).padStart(2, "0")}:00`}
              </text>
            ))}
            <text className="phase-axis-label" x={PV_L - 8} y={PV_T + 8} textAnchor="end">
              Sun
            </text>
            <text className="phase-axis-label" x={PV_L - 8} y={PV_T + PV_PLOT_H} textAnchor="end">
              0°
            </text>

            {/* 18:00 local forecast issue & evening demand ramp reference */}
            <line
              className="phase-issue-line"
              x1={pvX(18)}
              x2={pvX(18)}
              y1={PV_T - 4}
              y2={PV_T + PV_PLOT_H}
            />
            <text className="phase-issue-label svg-halo" x={pvX(18) + 6} y={PV_T + 8} textAnchor="start">
              18:00 issue
            </text>
          </g>

          <g clipPath="url(#pv-plot-clip)" aria-hidden="true">
            {/* Ontario control solar profile stays anchored to standard time */}
            <path className="phase-curve-control" d={STANDARD_CURVE} />
            <line
              className="phase-peak-control"
              x1={pvX(12)}
              x2={pvX(12)}
              y1={PV_T + 14}
              y2={PV_T + PV_PLOT_H}
            />

            {/* BC & Alberta solar profile shifts +60 min on the wall clock after Nov 1 2026 */}
            <motion.g initial={false} animate={{ x: shiftX }} transition={move}>
              <path className="phase-area-solar" d={STANDARD_AREA} />
              <path className="phase-curve-solar" d={STANDARD_CURVE} />
              <line
                className="phase-peak-solar"
                x1={pvX(12)}
                x2={pvX(12)}
                y1={PV_T + 14}
                y2={PV_T + PV_PLOT_H}
              />
              <circle className="phase-sun-dot" cx={pvX(12)} cy={PV_T + 14} r={4.5} />
              <circle className="phase-dusk-dot" cx={pvX(16.8)} cy={PV_T + PV_PLOT_H - 12} r={3.5} />
            </motion.g>

            {/* 60-minute split callout bracket */}
            <motion.g initial={false} animate={{ opacity: isPost ? 1 : 0 }} transition={fade}>
              <line
                className="phase-delta-bracket"
                x1={pvX(12)}
                x2={pvX(13)}
                y1={PV_T + 4}
                y2={PV_T + 4}
              />
              <line className="phase-delta-bracket" x1={pvX(12)} x2={pvX(12)} y1={PV_T} y2={PV_T + 8} />
              <line className="phase-delta-bracket" x1={pvX(13)} x2={pvX(13)} y1={PV_T} y2={PV_T + 8} />
              <text className="phase-delta-text svg-halo" x={pvX(12.5)} y={PV_T - 2} textAnchor="middle">
                +60m
              </text>
            </motion.g>
          </g>
        </svg>
      </div>

      <div className="phase-meta">
        <ul className="legend phase-legend" aria-label="Phase diagram key">
          <li>
            <span className="swatch swatch-solar-line" aria-hidden="true" />
            BC &amp; Alberta sun vs. clock
          </li>
          <li>
            <span className="swatch swatch-cobalt-dash" aria-hidden="true" />
            Ontario (control, EST)
          </li>
          <li>
            <span className="swatch swatch-teal-dash" aria-hidden="true" />
            18:00 forecast issue
          </li>
        </ul>
        <p className="phase-readout" role="status" aria-live="polite">
          {isPost
            ? "Post-Nov 1 2026: Ontario fell back (UTC−5) while BC (UTC−7) and Alberta (UTC−6) kept DST. Sun elevation sits 60 minutes later on their wall clocks relative to human schedule hours."
            : "Pre-change (2016–2025): all three grids fell back together each November, keeping wall-clock habit hours and solar elevation aligned across BC, Alberta and Ontario."}
        </p>
      </div>
    </div>
  );
}

// --- Interactive Model & Feature-Set Inspector ---

type FeatureFilter = "clock" | "sun" | "all";

const INPUT_BADGE: Record<string, { label: string; tone: "clock" | "sun" | "baseline" }> = {
  clock: { label: "Clock-hour", tone: "clock" },
  "clock + sun + UTC": { label: "Clock + sun + UTC", tone: "sun" },
  "past demand only": { label: "Past demand", tone: "baseline" },
};

const MAX_MAPE = 6.2;

export function ModelInspector({
  models,
  modelName,
}: {
  models: ModelRow[];
  modelName: (name: string) => string;
}) {
  const [filter, setFilter] = useState<FeatureFilter>("clock");
  const reduce = useReducedMotion();

  const filtered = models.filter((m) => {
    if (filter === "clock") return m.inputs !== "clock + sun + UTC";
    if (filter === "sun") return m.inputs === "clock + sun + UTC";
    return true;
  });

  const barPct = (v: number) => `${Math.min(100, Math.max(0, (v / MAX_MAPE) * 100)).toFixed(2)}%`;

  return (
    <div className="inspector-wrap">
      <div className="controls-bar">
        <div className="segmented" role="group" aria-label="Filter models by input set">
          <button type="button" aria-pressed={filter === "clock"} onClick={() => setFilter("clock")}>
            Clock-hour inputs
          </button>
          <button type="button" aria-pressed={filter === "sun"} onClick={() => setFilter("sun")}>
            Clock + sun + UTC inputs
          </button>
          <button type="button" aria-pressed={filter === "all"} onClick={() => setFilter("all")}>
            All models
          </button>
        </div>
        <ul className="legend" aria-label="Model delta bar key">
          <li>
            <span className="swatch swatch-before" aria-hidden="true" />
            28d before
          </li>
          <li>
            <span className="swatch swatch-rise" aria-hidden="true" />
            Error rose after Nov 1
          </li>
          <li>
            <span className="swatch swatch-drop" aria-hidden="true" />
            Error fell after Nov 1
          </li>
        </ul>
      </div>

      <div className="inspector-board" role="region" aria-label="Visual before and after error comparison by model">
        <div className="inspector-head" aria-hidden="true">
          <span>Model &amp; feature set</span>
          {REGIONS.map((r) => (
            <span key={r.id} className="inspector-col-head">
              {r.name}
            </span>
          ))}
        </div>

        <motion.div
          key={filter}
          className="inspector-rows"
          initial={reduce ? false : { opacity: 0.35 }}
          animate={{ opacity: 1 }}
          transition={reduce ? { duration: 0 } : { duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
        >
          {filtered.map((m) => {
            const badge = INPUT_BADGE[m.inputs] ?? { label: m.inputs, tone: "clock" as const };
            return (
              <div className="inspector-row" key={`${m.model}-${m.inputs}`}>
                <div className="inspector-model">
                  <span className="inspector-model-name">{modelName(m.model)}</span>
                  <span className={`input-pill tone-${badge.tone}`}>{badge.label}</span>
                </div>
                {REGIONS.map((r) => {
                  const [before, after] = m[r.id as RegionId] as [number, number];
                  const delta = after - before;
                  const rose = delta > 0.005;
                  const lo = Math.min(before, after);
                  const hi = Math.max(before, after);
                  return (
                    <div className="inspector-cell" key={r.id}>
                      <div className="inspector-cell-top">
                        <span className="inspector-region-mobile">{r.name}</span>
                        <span className="inspector-pair">
                          {before.toFixed(2)} → {after.toFixed(2)}%
                        </span>
                        <span className={`delta-tag ${rose ? "is-rise" : "is-drop"}`}>{signed(delta)}</span>
                      </div>
                      <div className="delta-track" aria-hidden="true">
                        <span className="delta-base" style={{ width: barPct(lo) }} />
                        <span
                          className={`delta-seg ${rose ? "is-rise" : "is-drop"}`}
                          style={{
                            left: barPct(lo),
                            width: `max(2px, ${(((hi - lo) / MAX_MAPE) * 100).toFixed(2)}%)`,
                          }}
                        />
                        <span className="delta-tick-before" style={{ left: barPct(before) }} />
                        <span className={`delta-dot-after ${rose ? "is-rise" : "is-drop"}`} style={{ left: barPct(after) }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            );
          })}
        </motion.div>
        <div className="inspector-scale" aria-hidden="true">
          <span className="inspector-scale-note">Scale: 0% to 6.2% MAPE (lower is better; exact values in tables below)</span>
        </div>
      </div>
    </div>
  );
}

// --- Verified ML Engineering & Validation Spec Strip ---

const ENGINEERING_SPECS: { title: string; metric: string; detail: string }[] = [
  {
    title: "PyTorch temporal CNN",
    metric: "135,617 weights / bit-exact resume",
    detail:
      "Eight dilated causal convolutions (1 to 128 h gaps, 511 h span over 336 h history) with atomic per-epoch checkpointing of weights, Adam state and epoch plus deterministic per-epoch RNG verified on CPU restarts.",
  },
  {
    title: "Zero-future-leakage gate",
    metric: "2 h AB / 24 h ON / 48 h BC lags",
    detail:
      "Every model reads demand through one WindowSet door at 18:00 issue time; an automated leakage test corrupts unpublished hours and fails if any forecast shifts.",
  },
  {
    title: "ONNX export parity",
    metric: "rtol 1e-4 / atol 1e-5 vs PyTorch",
    detail:
      "Dynamic-batch ONNX exports are validated against PyTorch on CPU via ONNX Runtime; any exported graph outside tolerance is deleted automatically.",
  },
  {
    title: "MLflow ledger & data seal",
    metric: "0 / 594 baseline losses",
    detail:
      "Every training seed, data version (5eb222bd8b34 sealed, d0cf2ef3d373 unsealed) and repair run is logged in MLflow; November 2026 stayed sealed until rules were locked.",
  },
  {
    title: "Independent audit",
    metric: "Pre-committed decisions/06",
    detail:
      "Judging thresholds were committed before opening November 2026 once, and an independent agent recomputed every 2026 table from scratch with matching numbers.",
  },
];

export function EngineeringSpecStrip() {
  return (
    <dl className="spec-strip" aria-label="ML engineering and validation specifications">
      {ENGINEERING_SPECS.map((s) => (
        <div className="spec-item" key={s.title}>
          <dt className="spec-title">{s.title}</dt>
          <dd className="spec-metric" translate="no">
            {s.metric}
          </dd>
          <dd className="spec-detail">{s.detail}</dd>
        </div>
      ))}
    </dl>
  );
}
