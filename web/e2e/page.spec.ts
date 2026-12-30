import AxeBuilder from "@axe-core/playwright";
import { expect, type Locator, type Page, test } from "@playwright/test";
import realChange from "../src/real-change.json" with { type: "json" };

const NAMES = ["BC", "Alberta", "Ontario (control)"];

function signed(v: number): string {
  const rounded = Number(v.toFixed(2));
  if (Object.is(rounded, -0) || rounded === 0) return "0.00";
  return `${rounded < 0 ? "−" : "+"}${Math.abs(rounded).toFixed(2)}`;
}

async function open(page: Page) {
  const errors: string[] = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text());
  });
  page.on("pageerror", (err) => errors.push(err.message));
  await page.goto("/");
  await expect(page.getByRole("slider")).toHaveCount(2);
  return errors;
}

test("every chart shows Ontario beside BC and Alberta", async ({ page }) => {
  const errors = await open(page);

  const rises = page.locator(".rises-svg");
  for (const name of NAMES) {
    await expect(rises.getByRole("region", { name: `${name}, eleven Novembers`, exact: true })).toBeVisible();
  }

  const repairGrid = page.locator(".repair-grid");
  for (const name of NAMES) {
    await expect(repairGrid.locator(".repair-region-head", { hasText: name })).toBeVisible();
  }
  await page.getByRole("button", { name: "PyTorch network", exact: true }).click();
  await expect(repairGrid.getByText("Fine-tune the last layer")).toBeVisible();
  for (const name of NAMES) {
    await expect(repairGrid.locator(".repair-region-head", { hasText: name })).toBeVisible();
  }

  for (const label of ["Forecast demand by hour", "Forecast against invented demand by hour"]) {
    for (const name of NAMES) {
      const panel = page.getByRole("region", { name: `${label}, ${name}`, exact: true });
      await expect(panel.locator(".line").first()).toBeVisible();
    }
  }
  expect(errors).toEqual([]);
});

test("the main chart switch changes values and moves Ontario off zero", async ({ page }) => {
  await open(page);
  const beyondBtn = page.getByRole("button", { name: "Beyond Ontario", exact: true });
  const rawBtn = page.getByRole("button", { name: "Rise in each region", exact: true });
  await expect(beyondBtn).toHaveAttribute("aria-pressed", "true");

  const rises = page.locator(".rises-svg");
  await expect(rises).toContainText("2026: +0.49");
  await expect(rises).toContainText("2026: −0.74");
  await expect(rises).toContainText("2026: 0.00");

  const ontario2026 = rises.getByRole("button", { name: /2026, Ontario \(control\)/ });
  const beforeBox = await ontario2026.boundingBox();
  expect(beforeBox).not.toBeNull();

  await rawBtn.click();
  await expect(rawBtn).toHaveAttribute("aria-pressed", "true");
  await expect(rises).toContainText("2026: +1.00");
  await expect(rises).toContainText("2026: −0.23");
  await expect(rises).toContainText("2026: +0.51");

  await page.waitForTimeout(420);
  const afterBox = await ontario2026.boundingBox();
  expect(afterBox).not.toBeNull();
  expect(afterBox!.x).toBeGreaterThan(beforeBox!.x + 15);
});

test("reduced motion moves dots immediately when switching", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await open(page);
  const rises = page.locator(".rises-svg");
  const ontario2026 = rises.getByRole("button", { name: /2026, Ontario \(control\)/ });
  const beforeBox = await ontario2026.boundingBox();

  await page.getByRole("button", { name: "Rise in each region", exact: true }).click();
  await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r))));
  const immediateBox = await ontario2026.boundingBox();
  await page.waitForTimeout(420);
  const settledBox = await ontario2026.boundingBox();
  expect(immediateBox!.x).toBeGreaterThan(beforeBox!.x + 15);
  expect(Math.abs(immediateBox!.x - settledBox!.x)).toBeLessThanOrEqual(1);
});

test("all charts can be used with the keyboard alone", async ({ page, request }) => {
  const forecast = await (await request.get("/api/forecast/latest")).json();
  await open(page);

  // Main rises chart: focus BC 2026 dot and step back with ArrowLeft to 2025.
  const bc2026 = page.locator(".rises-svg").getByRole("button", { name: /2026, BC:/ });
  await bc2026.focus();
  await expect(bc2026).toBeFocused();
  await page.keyboard.press("ArrowLeft");
  await expect(page.locator(".rises-wrap .readout-bar")).toContainText("2025, BC: +0.21 points beyond Ontario");

  // Repair chart: focus a cell and inspect readout.
  const repairCell = page.locator(".repair-cell").first();
  await repairCell.focus();
  await expect(repairCell).toBeFocused();
  await expect(page.locator(".repairs-wrap .readout-bar")).toContainText("BC, Retrain, 3 days:");
  await page.keyboard.press("ArrowRight");
  await expect(page.locator(".repairs-wrap .readout-bar")).toContainText("Alberta, Retrain, 3 days:");
  await page.keyboard.press("ArrowDown");
  await expect(page.locator(".repairs-wrap .readout-bar")).toContainText("Alberta, Retrain, 7 days:");
  await expect(page.locator(".repair-cell[tabindex='0']")).toHaveCount(1);

  // Daily preview slider keyboard navigation.
  const slider = page.getByRole("slider").first();
  await slider.focus();
  await expect(slider).toBeFocused();
  await page.keyboard.press("Home");
  await page.keyboard.press("ArrowRight");
  const bc = forecast.regions.find((r: { region: string }) => r.region === "BC").by_hour[1].y_pred_mw;
  const text = `${Math.round(bc).toLocaleString("en-CA")} MW`;
  await expect(slider).toHaveAttribute("aria-valuetext", new RegExp(`^01:00\\. BC: Forecast ${text}`));
  await expect(page.getByRole("region", { name: "Forecast demand by hour, BC" })).toContainText(text);
});

const IDS = ["BC", "AB", "ON_EX_NW"] as const;
const pair = (v: number[]) => `${v[0]!.toFixed(2)} → ${v[1]!.toFixed(2)}`;

/** Every body row of a table as its cell texts, so a swapped column can't pass. */
const cells = (table: Locator) =>
  table.locator("tbody tr").evaluateAll((rows) => rows.map((r) => [...r.children].map((c) => c.textContent!.trim())));

test("every number in the text and tables sits where real-change.json says", async ({ page }) => {
  await open(page);
  const { rises, models, repairs, tried } = realChange;
  const past = rises.filter((r) => r.year < 2026);
  const now = rises.find((r) => r.year === 2026)!;
  const span = (id: "BC" | "AB") => {
    const v = past.map((r) => r.beyond[id]);
    return `${signed(Math.min(...v))} to ${signed(Math.max(...v))}`;
  };
  await expect(page.locator(".lead")).toContainText(
    `${signed(now.beyond.BC)} percentage points in BC (ordinary years ${span("BC")}) and by ${signed(now.beyond.AB)} in Alberta (${span("AB")})`,
  );
  // As in docs/RESULTS.md, from the independent recalculation.
  await expect(page.locator(".lead")).toContainText("about 1.5 points in BC or 1 in Alberta");
  await expect(page.getByText(`${tried.helped} of ${tried.cells} checks in BC and Alberta`)).toBeVisible();

  await page.getByText("All eleven years (table)").click();
  expect(await cells(page.getByRole("region", { name: "Rise in forecast error by year" }))).toEqual(
    rises.map((r) => [String(r.year), ...[r.BC, r.AB, r.ON_EX_NW, r.beyond.BC, r.beyond.AB].map(signed)]),
  );

  await page.getByText("Models with sun and UTC inputs").click();
  for (const [name, sun] of [["clock-hour inputs", false], ["clock, sun and UTC inputs", true]] as const) {
    const rows = await cells(page.getByRole("region", { name: `Average error before and after, ${name}` }));
    const wanted = models.filter((m) => (m.inputs === "clock + sun + UTC") === sun);
    expect(rows.map((r) => r.slice(1))).toEqual(wanted.map((m) => IDS.map((id) => pair(m[id]))));
  }

  await page.getByText("All repair numbers (LightGBM)").click();
  for (const [button, model] of [["LightGBM", "lightgbm"], ["PyTorch network", "scratch-net"]] as const) {
    await page.getByRole("button", { name: button, exact: true }).click();
    const rows = await cells(page.getByRole("region", { name: "Repair gains table" }));
    const wanted = repairs.filter((r) => r.model === model);
    expect(rows).toHaveLength(wanted.length);
    for (const r of wanted) {
      const found = rows.find((c) => c[0] === NAMES[IDS.indexOf(r.region as "BC")] && c[1] === METHODS[r.method] && c[2] === String(r.days))!;
      expect(found[3]).toBe(signed(r.gain) + (r.helped ? " (above all ten)" : ""));
      const [lo, hi] = [r.lo ?? r.min!, r.hi ?? r.max!];
      expect(found[4]).toBe(`${r.lo === undefined ? "" : "95% range: "}${signed(lo)} to ${signed(hi)}`);
    }
  }
});

const METHODS: Record<string, string> = {
  retrain: "Retrain",
  reweight_recent: "Reweight recent days",
  fine_tune_last_layer: "Fine-tune the last layer",
  shift_clock: "Feed it the old clock",
};

// The two charts are read the way a person does: a mark's place against the printed axis, under the printed heading.
test("every mark in the main chart is drawn at its value", async ({ page }) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await open(page);
  for (const [button, beyond] of [["Beyond Ontario", true], ["Rise in each region", false]] as const) {
    await page.getByRole("button", { name: button, exact: true }).click();
    await page.waitForTimeout(100);
    const drawn = await page.locator(".rises-svg").evaluate((svg) => {
      const mid = (e: Element) => {
        const b = e.getBoundingClientRect();
        return { x: b.x + b.width / 2, y: b.y + b.height / 2 };
      };
      const tick = (t: string) => mid([...svg.querySelectorAll(".axis-tick")].find((e) => e.textContent === t)!).x;
      const [lo, hi] = [tick("−2"), tick("+2")];
      const value = (x: number) => -2 + (4 * (x - lo)) / (hi - lo);
      const heads = [...svg.querySelectorAll(".region-heading")].map((e) => ({ name: e.textContent!, y: mid(e).y }));
      const row = (y: number) => heads.filter((h) => h.y < y).at(-1)!.name; // the heading above it
      return {
        dots: [...svg.querySelectorAll(".dot-node")].map((e) => {
          const at = mid(e.querySelector(".dot-2026, .dot-ordinary")!);
          return { region: row(at.y), year: e.getAttribute("aria-label")!.slice(0, 4), value: value(at.x) };
        }),
        ends: [...svg.querySelectorAll<SVGLineElement>(".pen-whisker")]
          .filter((e) => e.getAttribute("x1") === e.getAttribute("x2"))
          .map((e) => ({ region: row(mid(e).y), value: value(mid(e).x) })),
      };
    });
    expect(drawn.dots).toHaveLength(33);
    for (const d of drawn.dots) {
      const id = IDS[NAMES.indexOf(d.region)]!;
      const r = realChange.rises.find((x) => String(x.year) === d.year)!;
      const wanted = !beyond ? r[id] : id === "ON_EX_NW" ? 0 : r.beyond[id];
      expect(Math.abs(d.value - wanted), `${d.year} ${d.region}`).toBeLessThan(0.03);
    }
    const ends = (["BC", "AB"] as const).flatMap((id) => realChange.ranges[id].map((v) => ({ region: NAMES[IDS.indexOf(id)]!, v })));
    drawn.ends.forEach((e, i) => {
      expect(e.region).toBe(ends[i]!.region);
      expect(Math.abs(e.value - ends[i]!.v)).toBeLessThan(0.03);
    });
    expect(drawn.ends).toHaveLength(4);
  }
});

test("every mark in the repair chart is drawn at its value", async ({ page }) => {
  await open(page);
  for (const [button, model] of [["LightGBM", "lightgbm"], ["PyTorch network", "scratch-net"]] as const) {
    await page.getByRole("button", { name: button, exact: true }).click();
    const drawn = await page.locator(".repair-grid").evaluate((grid) => {
      const box = (e: Element) => e.getBoundingClientRect();
      const mid = (e: Element) => box(e).x + box(e).width / 2;
      const nearest = (es: Element[], x: number) => es.reduce((a, b) => (Math.abs(mid(b) - x) < Math.abs(mid(a) - x) ? b : a));
      const heads = [...grid.querySelectorAll(".repair-region-head")];
      const axes = [...grid.querySelectorAll(".repair-axis-col")];
      return [...grid.querySelectorAll(".repair-cell")].map((cell) => {
        const ticks = [...nearest(axes, mid(cell)).children].map((e) => ({ x: mid(e), v: Number(e.textContent!.replace("−", "-")) }));
        const [a, b] = [ticks[0]!, ticks.find((t) => t.v === 0)!];
        const value = (x: number) => a.v + ((b.v - a.v) * (x - a.x)) / (b.x - a.x);
        const bar = cell.querySelector(".r-bar, .r-ci");
        return {
          region: nearest(heads, mid(cell)).textContent!,
          method: cell.closest(".repair-group")!.querySelector("strong")!.textContent!,
          days: cell.closest(".repair-row")!.querySelector(".repair-days")!.textContent!,
          gain: value(mid(cell.querySelector(".r-dot")!)),
          lo: bar && value(box(bar).left),
          hi: bar && value(box(bar).right),
          pixel: value(b.x + 1),
          ring: cell.querySelector(".is-helped") !== null,
        };
      });
    });
    const wanted = realChange.repairs.filter((r) => r.model === model);
    expect(drawn).toHaveLength(wanted.length);
    for (const d of drawn) {
      const what = `${model} ${d.region} ${d.method} ${d.days}`;
      const r = wanted.find((x) => NAMES[IDS.indexOf(x.region as "BC")] === d.region && METHODS[x.method] === d.method && `${x.days}d` === d.days)!;
      const near = 2 * d.pixel;
      expect(Math.abs(d.gain - r.gain), what).toBeLessThan(near);
      expect(d.ring, what).toBe(r.helped);
      if (d.lo === null) expect([r.lo, r.hi], what).toEqual([0, 0]);
      else {
        expect(Math.abs(d.lo - (r.lo ?? r.min!)), what).toBeLessThan(near);
        expect(Math.abs(d.hi! - (r.hi ?? r.max!)), what).toBeLessThan(near);
      }
    }
  }
});

test("a broken answer, or one with no label, leaves the real results up and the notice on", async ({ page }) => {
  await page.route("**/api/forecast/latest", (route) => route.fulfill({ json: {} }));
  await page.goto("/");
  await expect(page.getByText("the service sent an answer it can't read")).toBeVisible();
  await expect(page.locator(".rises-svg")).toBeVisible();
  await expect(page.getByText("Demo with invented data.")).toBeVisible();
});

test("text and dots in the main chart keep their size on a phone, and the page doesn't jump", async ({ page }) => {
  await page.addInitScript(() => {
    (window as any).shift = 0;
    new PerformanceObserver((l) => l.getEntries().forEach((e: any) => ((window as any).shift += e.value))).observe({ type: "layout-shift", buffered: true });
  });
  await open(page);
  await page.waitForTimeout(300);
  expect(await page.evaluate(() => (window as any).shift)).toBeLessThan(0.1);
  const scale = await page.locator(".rises-svg").evaluate((e) => e.getBoundingClientRect().width / (e as SVGSVGElement).viewBox.baseVal.width);
  expect(12 * scale).toBeGreaterThan(10.5); // axis numbers are 12 units tall
});

test("invented section is clearly labelled and banner does not sit over real results", async ({ page }) => {
  await open(page);
  const demo = page.locator(".demo-section");
  const banner = demo.getByText("Demo with invented data.");
  await expect(banner).toBeVisible();
  await expect(demo).toContainText("No live forecasts have been published.");
  // The banner lives inside .demo-section, below the real results header and main chart.
  const mainChartBox = await page.locator(".strip-frame").boundingBox();
  const bannerBox = await banner.boundingBox();
  expect(bannerBox!.y).toBeGreaterThan(mainChartBox!.y + mainChartBox!.height);
});

test("no horizontal overflow at 360, 390, 768 and 1440 px, clean axe scan, no console errors", async ({ page }) => {
  const errors = await open(page);
  for (const width of [360, 390, 768, 1440]) {
    await page.setViewportSize({ width, height: 800 });
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    expect(overflow, `overflow at ${width}px`).toBeLessThanOrEqual(0);
  }
  await page.locator("summary").first().click();
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations.map((v) => `${v.id}: ${v.nodes[0]?.html}`)).toEqual([]);
  expect(errors).toEqual([]);
});

test("copy avoids forbidden words", async ({ page }) => {
  await open(page);
  const text = await page.locator("body").innerText();
  for (const word of [/\bfirst\b/i, /\bonly\b/i, /\bproves\b/i, /\bno effect\b/i]) {
    expect(text).not.toMatch(word);
  }
});

test("the miss is called yesterday's only when it is", async ({ page, request }) => {
  const scores = await (await request.get("/api/scores")).json();
  const now = Date.parse(new Date().toLocaleDateString("en-CA", { timeZone: "America/Toronto" }));
  const dates = { "Yesterday's miss": 1, "Latest miss": 3 };
  for (const [heading, daysAgo] of Object.entries(dates)) {
    for (const m of scores.latest) m.window_date = new Date(now - daysAgo * 864e5).toISOString().slice(0, 10);
    await page.route("**/api/scores", (route) => route.fulfill({ json: scores }));
    await open(page);
    await expect(page.getByRole("heading", { name: heading })).toBeVisible();
  }
});

test("real data has no demo banner, and an old forecast says so", async ({ page }) => {
  for (const path of ["forecast/latest", "scores"]) {
    await page.route(`**/api/${path}`, async (route) => {
      const text = await (await route.fetch()).text();
      await route.fulfill({
        contentType: "application/json",
        body: text.replaceAll('"synthetic"', '"staged"').replace(/"window_date":"[\d-]+"/, '"window_date":"2026-11-20"'),
      });
    });
  }
  await open(page);
  await expect(page.getByText("Demo with invented data.")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Latest forecast" })).toBeVisible();
  await expect(page.getByText("This is not today's")).toBeVisible();
});

test("before the first forecast, and when the service is down", async ({ page }) => {
  await page.route("**/api/forecast/latest", (route) => route.fulfill({ status: 404, json: { detail: "none" } }));
  await page.route("**/api/scores", (route) => route.fulfill({ status: 503, json: { detail: "down" } }));
  await page.goto("/");
  await expect(page.getByText("No forecast yet.")).toBeVisible();
  await expect(page.getByRole("alert")).toHaveText(/couldn't be loaded/);
});

test("phase visualizer and model feature-set inspector toggle cleanly", async ({ page }) => {
  await open(page);
  const preBtn = page.getByRole("button", { name: "Pre-change (all aligned)", exact: true });
  const postBtn = page.getByRole("button", { name: "Post-Nov 1 2026 (60m split)", exact: true });
  await expect(postBtn).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".phase-readout")).toContainText("Post-Nov 1 2026");

  await preBtn.click();
  await expect(preBtn).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".phase-readout")).toContainText("Pre-change (2016–2025)");

  const rows = page.locator(".inspector-row");
  const clockCount = realChange.models.filter((m) => m.inputs !== "clock + sun + UTC").length;
  const sunCount = realChange.models.filter((m) => m.inputs === "clock + sun + UTC").length;
  await expect(rows).toHaveCount(clockCount);

  await page.getByRole("button", { name: "Clock + sun + UTC inputs", exact: true }).click();
  await expect(rows).toHaveCount(sunCount);

  await page.getByRole("button", { name: "All models", exact: true }).click();
  await expect(rows).toHaveCount(realChange.models.length);
});
