import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The dev server runs on 5173: the only origin the Agent API allows (CORS).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true },
  test: { environment: "node" },
});
