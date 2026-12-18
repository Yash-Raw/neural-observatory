import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  base: "./",
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("vite/preload-helper") || id.includes("commonjsHelpers")) {
            return "vendor-react";
          }
          if (!id.includes("node_modules")) return undefined;
          if (
            id.includes("/react/") ||
            id.includes("/react-dom/") ||
            id.includes("/scheduler/")
          ) {
            return "vendor-react";
          }
          if (
            id.includes("/three/") ||
            id.includes("/@react-three/") ||
            id.includes("/three-stdlib/") ||
            id.includes("/troika-")
          ) {
            return "vendor-three";
          }
          if (id.includes("/echarts/") || id.includes("/zrender/")) {
            return "vendor-echarts";
          }
          return undefined;
        },
      },
    },
    chunkSizeWarningLimit: 900,
  },
  server: {
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
    },
  },
});
