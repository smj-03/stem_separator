import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// W trybie deweloperskim zapytania /api trafiają do serwera `stemsep serve` (domyślnie :8000)
const apiTarget = process.env.STEMSEP_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { "/api": apiTarget },
  },
});
