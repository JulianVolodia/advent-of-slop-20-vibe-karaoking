// Copies the ONNX Runtime web files the app loads (WebGPU and WASM) from the installed onnxruntime-web package into
// public/ort, so that `vite` and `vite build` serve them. Runs before dev and build (see predev and prebuild in
// package.json). The files are not kept in git: the package version pins them.
import { copyFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const from = join(root, 'node_modules', 'onnxruntime-web', 'dist');
const to = join(root, 'public', 'ort');
const names = [
  'ort-wasm-simd-threaded.asyncify.mjs',
  'ort-wasm-simd-threaded.asyncify.wasm',
  'ort-wasm-simd-threaded.jsep.mjs',
  'ort-wasm-simd-threaded.jsep.wasm',
];

mkdirSync(to, { recursive: true });
for (const name of names) copyFileSync(join(from, name), join(to, name));
console.log(`copied ${names.length} ONNX Runtime files to public/ort`);
