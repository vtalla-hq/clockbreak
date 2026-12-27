// One steady request rate per run: k6 keeps sending even when answers get slow, as real visitors would.
import { check } from "k6";
import http from "k6/http";

const PATHS = ["/api/forecast/latest", "/api/scores", "/api/comparisons", "/"];

export const options = {
  scenarios: {
    steady: {
      executor: "constant-arrival-rate",
      rate: Number(__ENV.RATE),
      timeUnit: "1s",
      duration: "20s",
      preAllocatedVUs: 100,
      maxVUs: 400,
    },
  },
  summaryTrendStats: ["med", "p(95)", "p(99)", "max"],
};

export default function () {
  const path = PATHS[__ITER % PATHS.length];
  const response = http.get(`http://api:8000${path}`, { tags: { path }, headers: { "Accept-Encoding": "gzip" } });
  check(response, { "200": (r) => r.status === 200 });
}

export function handleSummary(data) {
  return { stdout: `RESULT ${JSON.stringify({ rate: Number(__ENV.RATE), metrics: data.metrics })}\n` };
}
