import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// The dev server runs on 5173: the only origin the Agent API allows (CORS).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true },
  test: {
    environment: "node",
    // Vitest replaces every .css file with an empty string unless it is listed here (even with ?raw).
    // The contrast test reads the real src/styles.css through ?raw, so that one file must be kept.
    css: { include: [/src\/styles\.css/] },
  },
});
