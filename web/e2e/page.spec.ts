import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";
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

  for (const label of ["Forecast demand by hour", "Forecast against real demand by hour"]) {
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

test("numbers on the page match real-change.json", async ({ page }) => {
  await open(page);

  // Headline 2026 beyond-Ontario figures.
  const r2026 = realChange.rises.find((r) => r.year === 2026)!;
  await expect(page.locator(".lead")).toContainText(signed(r2026.beyond.BC));
  await expect(page.locator(".lead")).toContainText(signed(r2026.beyond.AB));

  // Expand all eleven years table and check every row.
  await page.getByText("All eleven years (table)").click();
  const risesTable = page.getByRole("region", { name: "Rise in forecast error by year" });
  for (const row of realChange.rises) {
    const tr = risesTable.locator("tbody tr", { hasText: String(row.year) });
    await expect(tr).toContainText(signed(row.BC));
    await expect(tr).toContainText(signed(row.AB));
    await expect(tr).toContainText(signed(row.ON_EX_NW));
    await expect(tr).toContainText(signed(row.beyond.BC));
    await expect(tr).toContainText(signed(row.beyond.AB));
  }

  // Models table (clock + sun details).
  const clockTable = page.getByRole("region", { name: "Average error before and after, clock-hour inputs" });
  for (const m of realChange.models.filter((x) => x.inputs !== "clock + sun + UTC")) {
    await expect(clockTable).toContainText(`${m.BC[0]!.toFixed(2)} → ${m.BC[1]!.toFixed(2)}`);
    await expect(clockTable).toContainText(`${m.AB[0]!.toFixed(2)} → ${m.AB[1]!.toFixed(2)}`);
    await expect(clockTable).toContainText(`${m.ON_EX_NW[0]!.toFixed(2)} → ${m.ON_EX_NW[1]!.toFixed(2)}`);
  }
  await page.getByText("Models with sun and UTC inputs").click();
  const sunTable = page.getByRole("region", { name: "Average error before and after, clock, sun and UTC inputs" });
  for (const m of realChange.models.filter((x) => x.inputs === "clock + sun + UTC")) {
    await expect(sunTable).toContainText(`${m.BC[0]!.toFixed(2)} → ${m.BC[1]!.toFixed(2)}`);
  }

  // Repairs table for LightGBM and PyTorch network.
  await page.getByText("All repair numbers (LightGBM)").click();
  const repairTable = page.getByRole("region", { name: "Repair gains table" });
  for (const r of realChange.repairs.filter((x) => x.model === "lightgbm").slice(0, 6)) {
    await expect(repairTable).toContainText(signed(r.gain));
  }
  await page.getByRole("button", { name: "PyTorch network", exact: true }).click();
  for (const r of realChange.repairs.filter((x) => x.model === "scratch-net" && x.helped)) {
    await expect(repairTable).toContainText(signed(r.gain));
  }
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
