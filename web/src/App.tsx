import { type ReactNode, useEffect, useState } from "react";
import { type Comparison, type Forecast, get, REGIONS, type Scores } from "./api";
import { BeforeAfter, HourPanels } from "./charts";

const MODEL_NAMES: Record<string, string> = {
  "same-hour-last-week": "same hour last week (simple baseline)",
  "same-hour-yesterday": "same hour, latest published day (simple baseline)",
};
const modelName = (name: string) => MODEL_NAMES[name] ?? name;
const day = (iso: string) =>
  new Date(`${iso}T12:00:00Z`).toLocaleDateString("en-CA", { weekday: "long", day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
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

export function App() {
  const forecast = useApi<Forecast>("/api/forecast/latest");
  const scores = useApi<Scores>("/api/scores");
  const comparisons = useApi<Comparison[]>("/api/comparisons");

  const labels = [
    forecast.state === "ready" && forecast.data?.data_label,
    ...(scores.state === "ready" ? (scores.data?.days ?? []).map((d) => d.data_label) : []),
    ...(comparisons.state === "ready" ? (comparisons.data ?? []).map((c) => c.data_label) : []),
  ];

  return (
    <>
      {labels.includes("synthetic") && (
        <aside className="banner" aria-label="Demo notice">
          <strong>Demo with invented data.</strong> The demand here is synthetic and the publishing times are simulated.
          It says nothing about the real provinces.
        </aside>
      )}
      <header>
        <h1>ClockBreak</h1>
        <p>
          BC and Alberta stopped changing their clocks in November 2026. Ontario didn't. Do forecasts of power demand
          get worse where the clock rule changed?
        </p>
      </header>
      <main>
        <ForecastSection value={forecast} />
        <MissSection value={scores} />
        <CompareSection value={comparisons} />
      </main>
      <footer>
        <p>
          Not for real grid operations. Ontario leaves out its Northwest zone. Demand from BC Hydro, AESO and IESO.
        </p>
      </footer>
    </>
  );
}

function ForecastSection({ value }: { value: Loaded<Forecast> }) {
  const date = value.state === "ready" ? value.data?.window_date : undefined;
  const now = today();
  const title = !date || date === now ? "Today's forecast" : date > now ? "Tomorrow's forecast" : "Latest forecast";
  return (
    <section aria-labelledby="forecast">
      <h2 id="forecast">{title}</h2>
      <Show
        value={value}
        empty="No forecast yet. Live forecasts start after the main analysis is finished, so its November data stays unseen until then."
      >
        {(f) => (
          <>
            <p>
              {day(f.window_date)}. Model: {modelName(f.model)}.
              {f.window_date < now && <strong> This is not today's: the daily job hasn't published one.</strong>}
            </p>
            <HourPanels
              label="Forecast demand by hour"
              unit="MW"
              digits={0}
              panels={f.regions.map((r) => ({
                region: r.region,
                lines: [
                  { name: "Forecast", tone: "main", points: r.by_hour.map((h) => ({ hour: h.local_hour, value: h.y_pred_mw })) },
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
    </section>
  );
}

function MissSection({ value }: { value: Loaded<Scores> }) {
  const [yesterday] = useState(() => new Date(Date.parse(`${today()}T12:00:00Z`) - 864e5).toISOString().slice(0, 10));
  // Nothing may be out for yesterday yet, and then the heading mustn't claim it is.
  const none = value.state === "ready" && !value.data?.latest.some((m) => m.window_date === yesterday);
  return (
    <section aria-labelledby="miss">
      <h2 id="miss">{none ? "Latest miss" : "Yesterday's miss"}</h2>
      <Show value={value} empty="No scores yet.">
        {(s) =>
          s.latest.length === 0 ? (
            <p className="empty">No scores yet. A day is scored once its real demand has been published.</p>
          ) : (
            <>
              <p>
                The newest day with published demand. Alberta publishes within hours, Ontario after about a day and BC
                after about two, so the dates differ.
              </p>
              <HourPanels
                label="Forecast against real demand by hour"
                unit="MW"
                digits={0}
                panels={s.latest.map((m) => ({
                  region: m.region,
                  note: `${m.window_date === yesterday ? "Yesterday" : day(m.window_date)}: off by ${m.models[m.headline_model]!.mape.toFixed(2)}% on average`,
                  lines: [
                    { name: "Forecast", tone: "main", points: m.by_hour.map((h) => ({ hour: h.local_hour, value: h.y_pred_mw })) },
                    { name: "Actual demand", tone: "other", points: m.by_hour.map((h) => ({ hour: h.local_hour, value: h.y_mw })) },
                  ],
                }))}
              />
              <h3>Average so far</h3>
              <div className="scroll" tabIndex={0} role="region" aria-label="Average error by model">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Region</th>
                      <th scope="col">Model</th>
                      <th scope="col">Error (MAPE)</th>
                      <th scope="col">Days</th>
                    </tr>
                  </thead>
                  <tbody>
                    {REGIONS.flatMap((r) =>
                      s.summary
                        .filter((row) => row.region === r.id)
                        .map((row) => (
                          <tr key={r.id + row.model}>
                            <th scope="row">{r.name}</th>
                            <td>{modelName(row.model)}</td>
                            <td>{row.mape.toFixed(2)}%</td>
                            <td>{row.days}</td>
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
    </section>
  );
}

function CompareSection({ value }: { value: Loaded<Comparison[]> }) {
  const [chosen, setChosen] = useState(0);
  return (
    <section aria-labelledby="compare">
      <h2 id="compare">Before and after the clock change</h2>
      <Show value={value} empty="No comparison yet.">
        {(all) => {
          const c = all[chosen];
          if (!c) return <p className="empty">No comparison yet.</p>;
          const year = c.change.slice(0, 4);
          return (
            <>
              {all.length > 1 && (
                <label className="pick">
                  Year{" "}
                  <select value={chosen} onChange={(e) => setChosen(Number(e.target.value))}>
                    {all.map((x, i) => (
                      <option value={i} key={x.period}>
                        {x.change.slice(0, 4)}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <p>
                {year < "2026"
                  ? `In ${year} every region changed its clocks. This is a normal year, for comparison.`
                  : "In 2026 only Ontario changed its clocks."}{" "}
                Average forecast error in the four weeks each side of {day(c.change)}. Model: {modelName(c.model)}.
              </p>
              <BeforeAfter data={c} />
              <p className="note">
                Brackets are 95% block-bootstrap ranges from four one-week blocks a side, so treat them as rough. MLflow
                run <code>{c.run_id.slice(0, 10)}</code>.
              </p>
              <h3>By hour of the day</h3>
              <HourPanels
                label="Forecast error by hour, before and after"
                unit="%"
                digits={2}
                sharedScale
                panels={c.regions.map((r) => ({
                  region: r.region,
                  lines: [
                    { name: "After", tone: "main", points: r.by_hour.map((h) => ({ hour: h.local_hour, value: h.after })) },
                    { name: "Before", tone: "other", points: r.by_hour.map((h) => ({ hour: h.local_hour, value: h.before })) },
                  ],
                }))}
              />
            </>
          );
        }}
      </Show>
    </section>
  );
}
