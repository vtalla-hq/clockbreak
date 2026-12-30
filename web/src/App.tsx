import { Component, type ReactNode, useEffect, useState } from "react";
import { type Forecast, get, REGIONS, type Scores } from "./api";
import { HourPanels, RepairsChart, RisesChart, signed } from "./charts";
import { EngineeringSpecStrip, ModelInspector, type ModelRow, PhaseVisualizer } from "./observatory";
import realChange from "./real-change.json";

const MODEL_NAMES: Record<string, string> = {
  "same-hour-yesterday": "Same hour, latest published day",
  "same-hour-last-week": "Same hour last week",
  lightgbm: "LightGBM",
  transformer: "Transformer (small, trained here)",
  "scratch-net": "PyTorch network (temporal CNN)",
  "chronos-3-mini": "Chronos 3 Mini (pretrained)",
  "chronos-3-mini-history-only": "Chronos 3 Mini (past demand)",
};

const DEMO_MODEL_NAMES: Record<string, string> = {
  "same-hour-last-week": "same hour last week (simple baseline)",
  "same-hour-yesterday": "same hour, latest published day (simple baseline)",
};

// Hosted without the service: the demo answers are files saved once, so nothing in that section is today's.
const SAVED = import.meta.env.MODE === "demo";
const modelName = (name: string) => MODEL_NAMES[name] ?? name;
const demoModelName = (name: string) => DEMO_MODEL_NAMES[name] ?? modelName(name);
const day = (iso: string) =>
  new Date(`${iso}T12:00:00Z`).toLocaleDateString("en-CA", {
    weekday: "long",
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
const utc = (iso: string) => `${iso.slice(0, 10)} ${iso.slice(11, 16)} UTC`;
const today = () => new Date().toLocaleDateString("en-CA", { timeZone: "America/Toronto" });

type Loaded<T> = { state: "loading" } | { state: "failed" } | { state: "ready"; data: T | null };

function useApi<T>(path: string): Loaded<T> {
  const [value, setValue] = useState<Loaded<T>>({ state: "loading" });
  useEffect(() => {
    let gone = false;
    get<T>(path).then(
      (data) => gone || setValue({ state: "ready", data }),
      () => gone || setValue({ state: "failed" }),
    );
    return () => {
      gone = true;
    };
  }, [path]);
  return value;
}

function Show<T>({ value, empty, children }: { value: Loaded<T>; empty: ReactNode; children: (data: T) => ReactNode }) {
  if (value.state === "loading") return <p role="status">Loading…</p>;
  if (value.state === "failed") return <p role="alert">This part couldn't be loaded. Try again in a minute.</p>;
  return value.data === null ? <p className="empty">{empty}</p> : <>{children(value.data)}</>;
}

/** A broken answer from the service must not take the real results down with it. */
class Guard extends Component<{ children: ReactNode }, { broken: boolean }> {
  state = { broken: false };
  static getDerivedStateFromError() {
    return { broken: true };
  }
  render() {
    return this.state.broken ? <p role="alert">This part couldn't be shown: the service sent an answer it can't read.</p> : this.props.children;
  }
}

const median = (values: number[]) => {
  const v = [...values].sort((a, b) => a - b);
  return (v[Math.floor((v.length - 1) / 2)]! + v[Math.ceil((v.length - 1) / 2)]!) / 2;
};

const ORDINARY = realChange.rises.filter((r) => r.year < 2026);
const RISE_2026 = realChange.rises.find((r) => r.year === 2026)!;
const BC_ORD_MIN = Math.min(...ORDINARY.map((r) => r.beyond.BC));
const BC_ORD_MAX = Math.max(...ORDINARY.map((r) => r.beyond.BC));
const AB_ORD_MIN = Math.min(...ORDINARY.map((r) => r.beyond.AB));
const AB_ORD_MAX = Math.max(...ORDINARY.map((r) => r.beyond.AB));

const rankOf2026 = (region: "BC" | "AB") =>
  1 + ORDINARY.filter((r) => r.beyond[region] > RISE_2026.beyond[region]).length;

// How far above a typical year a rise had to be to stand out from all ten.
const visible = (region: "BC" | "AB") => {
  const past = ORDINARY.map((r) => r.beyond[region]);
  return Math.round((Math.max(...past) - median(past)) * 10) / 10;
};
// Ontario's rings are drawn but aren't in the count.
const RINGS = realChange.repairs.filter((r) => r.helped && r.region !== "ON_EX_NW").length;

const CLOCK_MODELS = realChange.models.filter((m) => m.inputs !== "clock + sun + UTC");
const SUN_MODELS = realChange.models.filter((m) => m.inputs === "clock + sun + UTC");

export function App() {
  const forecast = useApi<Forecast>("/api/forecast/latest");
  const scores = useApi<Scores>("/api/scores");

  const labels = [
    ...(forecast.state === "ready" && forecast.data ? [forecast.data.data_label] : []),
    ...(scores.state === "ready" ? (scores.data?.days ?? []).map((d) => d.data_label) : []),
  ];
  // Anything not marked as real counts as invented.
  const invented = SAVED || labels.some((label) => label !== "staged");

  return (
    <>
      <a className="skip" href="#main">
        Skip to main content
      </a>
      <header className="site-header">
        <div className="masthead">
          <div className="masthead-brand">
            <span className="brand-mark" aria-hidden="true" />
            <span className="brand" translate="no">
              ClockBreak
            </span>
          </div>
          <div className="masthead-telemetry">
            <span className="masthead-note">November 2026 power demand forecasts</span>
            <span className="masthead-sep" aria-hidden="true" />
            <span className="masthead-code" translate="no">
              BC / AB vs ON_EX_NW
            </span>
          </div>
        </div>

        <div className="hero-opening">
          <h1>BC and Alberta stopped changing their clocks. Forecasts of their electricity demand didn't get clearly worse.</h1>
          <p className="lead">
            On 1 November 2026 Ontario set its clocks back an hour, and BC and Alberta didn't. Models that forecast
            tomorrow's demand had learned from years when all three did. In the four
            weeks after, their average error, measured against Ontario's, moved by <strong>{signed(RISE_2026.beyond.BC)} percentage points</strong> in BC (ordinary years {signed(BC_ORD_MIN)}{" "}
            to {signed(BC_ORD_MAX)}) and by <strong>{signed(RISE_2026.beyond.AB)}</strong> in Alberta ({signed(AB_ORD_MIN)}{" "}
            to {signed(AB_ORD_MAX)}). Ordinary Novembers differ so much that a break had to be about {visible("BC")} points in
            BC or {visible("AB")} in Alberta to stand out. Updating the models with new data didn't clearly help either.
          </p>
        </div>

        <div className="observatory-deck">
          <div className="telemetry-column" aria-label="Key November 2026 findings">
            <div className="kpi-card kpi-solar">
              <div className="kpi-top">
                <span className="kpi-region">BC beyond Ontario</span>
                <span className="kpi-rank">Rank {rankOf2026("BC")} of {realChange.rises.length}</span>
              </div>
              <p className="kpi-value">{signed(RISE_2026.beyond.BC)} pts</p>
              <p className="kpi-sub">
                95% range {signed(realChange.ranges.BC[0]!)} to {signed(realChange.ranges.BC[1]!)} — within ten ordinary Novembers
              </p>
            </div>

            <div className="kpi-card kpi-cobalt">
              <div className="kpi-top">
                <span className="kpi-region">Alberta beyond Ontario</span>
                <span className="kpi-rank">Rank {rankOf2026("AB")} of {realChange.rises.length}</span>
              </div>
              <p className="kpi-value">{signed(RISE_2026.beyond.AB)} pts</p>
              <p className="kpi-sub">
                95% range {signed(realChange.ranges.AB[0]!)} to {signed(realChange.ranges.AB[1]!)} — within ten ordinary Novembers
              </p>
            </div>

            <div className="kpi-card kpi-teal">
              <div className="kpi-top">
                <span className="kpi-region">Repairs above all ten winters</span>
                <span className="kpi-rank">Chance expectation ~{Math.round(realChange.tried.cells / realChange.rises.length)}</span>
              </div>
              <p className="kpi-value">
                {realChange.tried.helped} / {realChange.tried.cells}
              </p>
              <p className="kpi-sub">
                Retrain, reweight and last-layer tune across 3, 7, 14 and 28 days (clock shift judged by 95% range)
              </p>
            </div>
          </div>

          <PhaseVisualizer />
        </div>
      </header>

      <main id="main">
        <section className="band band-main" aria-labelledby="sec-rises">
          <h2 id="sec-rises">November 2026 against ten ordinary Novembers</h2>
          <p className="section-intro">
            How much the average error (MAPE, the miss as a percent of demand) rose from the 28 days before each year's
            November change date to the 28 days after. Averaged over the three models trained here: LightGBM, a small
            Transformer and a PyTorch network, told the clock hour but nothing about the sun. Their settings were chosen
            on months that include the 28 days before the 2026 change, so 2026's rise may look slightly too big.
          </p>
          <RisesChart rises={realChange.rises} ranges={realChange.ranges} />
        </section>

        <section className="band" aria-labelledby="sec-repairs">
          <h2 id="sec-repairs">Did any repair help?</h2>
          <p className="section-intro">
            A repair updates a model with a few days of data from after the change, or feeds it the old clock. A 2026 dot
            has to sit to the right of its ordinary-winter bar to count. {realChange.tried.helped} of{" "}
            {realChange.tried.cells} checks in BC and Alberta did; chance alone gives about{" "}
            {Math.round(realChange.tried.cells / realChange.rises.length)}. {RINGS} of the {realChange.tried.helped} have a
            ring in the PyTorch view; the rest used sun inputs, which aren't drawn. Ontario's ring isn't counted.
          </p>
          <RepairsChart repairs={realChange.repairs} />
        </section>

        <section className="band" aria-labelledby="sec-models">
          <h2 id="sec-models">Every model before and after, 2026</h2>
          <p className="section-intro">
            Average error (MAPE, %) in the 28 days before and after 1 November 2026 across all trained, pretrained and
            baseline models. Toggle input sets below to inspect before-to-after shifts; full verified tables follow.
            Lower is better.
          </p>
          <ModelInspector models={realChange.models} modelName={modelName} />
          <div className="models-tables-block">
            <h3 className="table-subheading">Clock-hour inputs and simple baselines</h3>
            <ModelsTable rows={CLOCK_MODELS} label="Average error before and after, clock-hour inputs" />
            <details className="sun-details">
              <summary>Models with sun and UTC inputs</summary>
              <ModelsTable rows={SUN_MODELS} label="Average error before and after, clock, sun and UTC inputs" />
            </details>
          </div>
        </section>

        <section className="band" aria-labelledby="sec-check">
          <h2 id="sec-check">How to check it</h2>
          <p className="section-intro">
            The scoring rules and decision thresholds were committed before November 2026 demand was opened, and a second
            agent recalculated the results with its own code. Code, decision notes and reproduction
            commands are in the repository on{" "}
            <a href="https://github.com/vtalla-hq/clockbreak">GitHub (vtalla-hq/clockbreak)</a>.
          </p>
          <EngineeringSpecStrip />
        </section>

        <section className="band demo-section" aria-labelledby="sec-demo">
          <h2 id="sec-demo">How a daily forecast page would look</h2>
          <p className="section-intro">
            No live forecasts have been published. The charts below show the daily forecast and miss layout built for a
            live feed.
          </p>
          {invented && (
            <aside className="banner" aria-label="Demo notice">
              <strong>Demo with invented data.</strong> The demand {SAVED ? "in these charts" : "in this section"} is
              synthetic and the publishing times are simulated. It says nothing about the real provinces.
              {SAVED && " This is a saved copy, not a live forecast."}
            </aside>
          )}
          <Guard>
            <ForecastSection value={forecast} />
          </Guard>
          <Guard>
            <MissSection value={scores} invented={invented} />
          </Guard>
        </section>
      </main>

      <footer>
        <p>
          Not for real grid operations. Ontario leaves out its Northwest zone. Error averages worked out from BC Hydro,
          AESO and IESO data. Made mostly by Claude Code agents, directed by the owner.
        </p>
      </footer>
    </>
  );
}

function ModelsTable({ rows, label }: { rows: ModelRow[]; label: string }) {
  const pair = (values: number[]) => `${values[0]!.toFixed(2)} → ${values[1]!.toFixed(2)}`;
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label={label}>
      <table>
        <thead>
          <tr>
            <th scope="col">Model</th>
            {REGIONS.map((r) => (
              <th scope="col" className="num" key={r.id}>
                {r.name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((m) => (
            <tr key={`${m.model}-${m.inputs}`}>
              <th scope="row">{modelName(m.model)}</th>
              <td className="num">{pair(m.BC)}</td>
              <td className="num">{pair(m.AB)}</td>
              <td className="num">{pair(m.ON_EX_NW)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ForecastSection({ value }: { value: Loaded<Forecast> }) {
  const date = value.state === "ready" ? value.data?.window_date : undefined;
  const now = today();
  const title = SAVED
    ? "A day's forecast"
    : !date || date === now
      ? "Today's forecast"
      : date > now
        ? "Tomorrow's forecast"
        : "Latest forecast";
  return (
    <div className="demo-sub">
      <h3 id="forecast">{title}</h3>
      <Show value={value} empty="No forecast yet. No live forecasts have been published.">
        {(f) => (
          <>
            <p>
              {day(f.window_date)}. Model: {demoModelName(f.model)}.
              {!SAVED && f.window_date < now && (
                <strong> This is not today's: the daily job hasn't published one.</strong>
              )}
            </p>
            <HourPanels
              label="Forecast demand by hour"
              unit="MW"
              digits={0}
              panels={f.regions.map((r) => ({
                region: r.region,
                lines: [
                  {
                    name: "Forecast",
                    tone: "main",
                    points: r.by_hour.map((h) => ({ hour: h.local_hour, value: h.y_pred_mw })),
                  },
                ],
              }))}
            />
            <p className="note">
              Computed {utc(f.created_at)} and committed to git {utc(f.committed_at)}, before the day began. Commit{" "}
              <code>{f.commit.slice(0, 10)}</code>, MLflow run <code>{f.run_id.slice(0, 10)}</code>. Each chart has its
              own scale.
            </p>
          </>
        )}
      </Show>
    </div>
  );
}

function MissSection({ value, invented }: { value: Loaded<Scores>; invented: boolean }) {
  const [yesterday] = useState(() => new Date(Date.parse(`${today()}T12:00:00Z`) - 864e5).toISOString().slice(0, 10));
  // Nothing may be out for yesterday yet, and then the heading mustn't claim it is.
  const none = value.state === "ready" && !value.data?.latest.some((m) => m.window_date === yesterday);
  return (
    <div className="demo-sub">
      <h3 id="miss">{none || SAVED ? "Latest miss" : "Yesterday's miss"}</h3>
      <Show value={value} empty="No scores yet.">
        {(s) =>
          s.latest.length === 0 ? (
            <p className="empty">No scores yet. A day is scored once its demand has been published.</p>
          ) : (
            <>
              <p>
                The newest day with published demand. Alberta publishes within hours, Ontario after about a day and BC
                after about two, so the dates differ.
              </p>
              <HourPanels
                label={`Forecast against ${invented ? "invented" : "real"} demand by hour`}
                unit="MW"
                digits={0}
                panels={s.latest.map((m) => ({
                  region: m.region,
                  note: `${!SAVED && m.window_date === yesterday ? "Yesterday" : day(m.window_date)}: off by ${m.models[m.headline_model]!.mape.toFixed(2)}% on average`,
                  lines: [
                    {
                      name: "Forecast",
                      tone: "main",
                      points: m.by_hour.map((h) => ({ hour: h.local_hour, value: h.y_pred_mw })),
                    },
                    {
                      name: invented ? "Actual demand (invented)" : "Actual demand",
                      tone: "other",
                      points: m.by_hour.map((h) => ({ hour: h.local_hour, value: h.y_mw })),
                    },
                  ],
                }))}
              />
              <h4>Average so far</h4>
              <div className="scroll" tabIndex={0} role="region" aria-label="Average error by model">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Region</th>
                      <th scope="col">Model</th>
                      <th scope="col" className="num">Error (MAPE)</th>
                      <th scope="col" className="num">Days</th>
                    </tr>
                  </thead>
                  <tbody>
                    {REGIONS.flatMap((r) =>
                      s.summary
                        .filter((row) => row.region === r.id)
                        .map((row) => (
                          <tr key={r.id + row.model}>
                            <th scope="row">{r.name}</th>
                            <td>{demoModelName(row.model)}</td>
                            <td className="num">{row.mape.toFixed(2)}%</td>
                            <td className="num">{row.days}</td>
                          </tr>
                        )),
                    )}
                  </tbody>
                </table>
              </div>
              {s.rejected.length > 0 && (
                <p role="note">
                  <strong>Not counted:</strong> {s.rejected.map((r) => `${r.file} (${r.problem})`).join("; ")}
                </p>
              )}
            </>
          )
        }
      </Show>
    </div>
  );
}
