import AxeBuilder from "@axe-core/playwright";
import { expect, type Page, test } from "@playwright/test";

const NAMES = ["BC", "Alberta", "Ontario (control)"];

async function open(page: Page) {
  await page.goto("/");
  await expect(page.getByRole("slider")).toHaveCount(3);
}

test("invented data is announced, and stays in view", async ({ page }) => {
  await open(page);
  const banner = page.getByText("Demo with invented data.");
  await expect(banner).toBeInViewport();
  await page.getByRole("heading", { name: "By hour of the day" }).scrollIntoViewIfNeeded();
  await expect(banner).toBeInViewport();
});

test("every chart shows Ontario with BC and Alberta", async ({ page }) => {
  await open(page);
  for (const label of ["Forecast demand by hour", "Forecast against real demand by hour", "Forecast error by hour, before and after"])
    for (const name of NAMES) {
      const panel = page.getByRole("region", { name: `${label}, ${name}`, exact: true });
      await expect(panel.locator(".line").first()).toBeVisible();
    }
  // The before/after chart is one picture: all three regions must fit on the screen together, phones included.
  const chart = page.locator(".dumbbells");
  await chart.evaluate((el) => el.scrollIntoView({ block: "end" }));
  for (const name of NAMES) await expect(chart.getByText(name, { exact: true })).toBeInViewport();
});

test("fits the screen and passes the accessibility scan", async ({ page }, info) => {
  await open(page);
  await page.locator("summary").first().click();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  const { violations } = await new AxeBuilder({ page }).analyze();
  expect(violations.map((v) => `${v.id}: ${v.nodes[0]?.html}`)).toEqual([]);
  await page.screenshot({ path: info.outputPath("page.png"), fullPage: true });
});

test("the charts can be read with the keyboard alone", async ({ page, request }) => {
  const forecast = await (await request.get("/api/forecast/latest")).json();
  await open(page);
  const slider = page.getByRole("slider").first();
  for (let i = 0; i < 5 && !(await slider.evaluate((el) => el === document.activeElement)); i++) await page.keyboard.press("Tab");
  await expect(slider).toBeFocused();
  await page.keyboard.press("Home");
  await page.keyboard.press("ArrowRight");
  const bc = forecast.regions.find((r: { region: string }) => r.region === "BC").by_hour[1].y_pred_mw;
  const text = `${Math.round(bc).toLocaleString("en-CA")} MW`;
  await expect(slider).toHaveAttribute("aria-valuetext", new RegExp(`^01:00\\. BC: Forecast ${text}`));
  await expect(page.getByRole("region", { name: "Forecast demand by hour, BC" })).toContainText(text);
});

test("another year can be picked", async ({ page }) => {
  await open(page);
  await expect(page.getByText("In 2026 only Ontario changed its clocks.")).toBeVisible();
  await page.getByLabel("Year").selectOption("2025");
  await expect(page.getByText("In 2025 every region changed its clocks.")).toBeVisible();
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
  for (const path of ["forecast/latest", "scores", "comparisons"])
    await page.route(`**/api/${path}`, async (route) => {
      const text = await (await route.fetch()).text();
      await route.fulfill({
        contentType: "application/json",
        body: text.replaceAll('"synthetic"', '"staged"').replace(/"window_date":"[\d-]+"/, '"window_date":"2026-11-20"'),
      });
    });
  await open(page);
  await expect(page.getByText("Demo with invented data.")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Latest forecast" })).toBeVisible();
  await expect(page.getByText("This is not today's")).toBeVisible();
});

test("before the first forecast, and when the service is down", async ({ page }) => {
  await page.route("**/api/forecast/latest", (route) => route.fulfill({ status: 404, json: { detail: "none" } }));
  await page.route("**/api/scores", (route) =>
    route.fulfill({ json: { latest: [], summary: [], days: [], rejected: [] } }),
  );
  await page.route("**/api/comparisons", (route) => route.fulfill({ status: 503, json: { detail: "down" } }));
  await page.goto("/");
  await expect(page.getByText("No forecast yet.")).toBeVisible();
  await expect(page.getByText("No scores yet.")).toBeVisible();
  await expect(page.getByRole("alert")).toHaveText(/couldn't be loaded/);
});
