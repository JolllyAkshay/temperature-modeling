import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// VITE_API_BASE points the page at the API, e.g. the Space's /fastapi path.
// Built as a static site, so it can be served from a free static Space or
// Cloudflare Pages (option A in the plan).
export default defineConfig({
  plugins: [react()],
  base: "./",
});
