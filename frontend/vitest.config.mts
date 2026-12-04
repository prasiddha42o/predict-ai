import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

// Component and unit tests (`npm test`). Next compiles the app itself; this
// config only needs JSX and the "@/" alias tsconfig defines.
export default defineConfig({
  resolve: { alias: { "@": fileURLToPath(new URL("./", import.meta.url)) } },
  test: {
    environment: "jsdom",
    include: ["**/*.test.{ts,tsx}"],
    exclude: ["node_modules/**", ".next/**"],
  },
});
