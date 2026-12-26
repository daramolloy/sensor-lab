/// <reference types="vitest/config" />
import { defineConfig } from 'vite';
import { resolve } from 'node:path';

// Same headers as public/_headers (Cloudflare Pages): cross-origin isolation for multi-threaded WASM.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Cross-Origin-Resource-Policy': 'same-origin',
};

// Relative base so the built app can be embedded under any path (the site will mount it at /lab).
export default defineConfig({
  base: './',
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 1200,
    rollupOptions: { input: { main: resolve(import.meta.dirname, 'index.html'), credits: resolve(import.meta.dirname, 'credits.html') } },
  },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  server: { headers: isolation },
  preview: { port: 4322, strictPort: true, headers: isolation },
  test: { include: ['tests/unit/**/*.test.ts'] },
});
