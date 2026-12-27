import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig(({ mode }) => ({
  plugins: [react()],
  // Saved answers from a synthetic record, for hosting without the service: python -m api.snapshot
  publicDir: mode === "demo" ? "demo" : false,
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
}));
