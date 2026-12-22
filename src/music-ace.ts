// Music made in the browser with ACE-Step 1.5 (turbo): int8 ONNX weights from julianvolodia/ace-step-1.5-onnx,
// about 4 GB, MIT licence. The weights are downloaded only after the person ticks Accept and Download in Models, and
// they are kept in the browser's private file storage (see ace-store.ts). The pipeline follows the Python reference:
// Qwen3 text encoder -> condition encoder (style and lyrics) -> 8-step DiT -> VAE decoder -> 16-bit stereo WAV at 48 kHz.
// Each large model is loaded, used and released in turn, so they never sit in memory together.

import * as ort from 'onnxruntime-web/webgpu';
import { PreTrainedTokenizer } from '@huggingface/transformers';
import { encodeWav, seededNormal } from './audio-tools';
import {
  chooseSeconds,
  FRAMES_PER_SECOND,
  halfToFloat,
  lyricText,
  META_BPM,
  META_KEY,
  META_TIME_SIGNATURE,
  promptText,
} from './ace-plan';
import { createStoredWriter, hasStored, listStored, removeAllStored, removeStored, storedFile } from './ace-store';
import { verifyStoredRepo, type VerifyResult } from './verify';
import { generateCodesGuided } from './lm5hz-cfg';
import { LM5HZ, mulberry32, tokenToCode, type Lm5hzSession } from './lm5hz';
import { codesConstraint, formatMetadataCot, targetCodesFor } from './lm5hz-constrained';

export interface OnnxDownloadProgress {
  file: string;
  loaded: number;
  total: number;
}

export const ACE_REPO = 'julianvolodia/ace-step-1.5-onnx';
const BASE_URL = `https://huggingface.co/${ACE_REPO}/resolve/main/`;
// Files the app writes itself. They sit under "local/", which the verification skips, as they are not repository files.
const COMPLETE_PATH = 'local/complete.json';

// The 5Hz LM writes the codes (docs/5hz-port.md). Its graph reads its weights from a file named by the graph.
const LM_GRAPH = 'lm/lm5hz_v2_wonly8.onnx';
// The weights are split in three files, each at most about 1.8 GB (the graph names them by tensor).
const LM_WEIGHTS = ['lm5hz_v2_wonly8_part00.data', 'lm5hz_v2_wonly8_part01.data', 'lm5hz_v2_wonly8_part02.data'];
const LM_TOKENIZER = 'lm/tokenizer/tokenizer.json';
const LM_TOKENIZER_CONFIG = 'lm/tokenizer/tokenizer_config.json';
const LM_CHAT_TEMPLATE = 'lm/tokenizer/chat_template.jinja';
// Turns the codes into the DiT context (the hints), as _decode_audio_codes_to_latents does.
const HINTS_GRAPH = 'lm/hints_5hz_to_25hz.onnx';
// The DiT in fp16 runs on the GPU; the int8 DiT is the fallback where WebGPU is not available.
const DIT_FP16 = 'dit/dit_step_fp16.onnx';
// The fp16 DiT weights are split in two parts, each below 1.8 GB (the graph names them by tensor).
const DIT_FP16_WEIGHTS = ['dit_step_fp16_part00.data', 'dit_step_fp16_part01.data'];
const DIT_INT8 = 'dit/dit_step_int8pc.onnx';

// The 5Hz metadata block uses the same bpm, key and time signature as the DiT text (ace-plan.ts); a null bpm is left out.
const LM_BPM = META_BPM;
const LM_KEY = META_KEY;
const LM_TIME_SIGNATURE = META_TIME_SIGNATURE;
const LM_TEMPERATURE = 0.85;
const LM_TOP_P = 0.9;
const LM_CFG_SCALE = 2;
const LM_INSTRUCTION = 'Generate audio semantic tokens based on the given conditions:';

// Every file the engine reads. Models menu verifies these against the repository hashes.
export const ACE_REQUIRED_FILES = [
  // The text encoder in fp16 (one file, weights inside): the int8 version lost about 20% of the text signal.
  'encoders/qwen3_embedding_fp16.onnx',
  'encoders/condition_encoder_int8.onnx',
  'encoders/condition_encoder_int8.onnx.data',
  DIT_INT8,
  'dit/dit_step_int8pc.onnx.data',
  DIT_FP16,
  ...DIT_FP16_WEIGHTS.map((name) => 'dit/' + name),
  'vae/vae_decoder.onnx',
  'browser/embed_tokens_fp16.bin',
  'browser/silence_head_3000_fp32.bin',
  'tokenizer/tokenizer.json',
  'tokenizer/tokenizer_config.json',
  LM_GRAPH,
  ...LM_WEIGHTS.map((name) => 'lm/' + name),
  LM_TOKENIZER,
  LM_TOKENIZER_CONFIG,
  LM_CHAT_TEMPLATE,
  HINTS_GRAPH,
];

const RATE = 48000; // the VAE decoder works at 48 kHz, stereo
const EMBED_DIM = 1024;
const LATENT_DIM = 64;
const REFER_FRAMES = 750;
const WINDOW = 300; // latent frames decoded at once (12 s), to keep memory low
const CONTEXT = 25; // extra latent frames (1 s) decoded on each side of a window, so the joins are smooth
const STEPS = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3];
const REPORT_EVERY = 4 * 1024 * 1024; // progress is reported every 4 MB, not for every network chunk

// Reports each stage, so the page can show what is happening.
export type AceStage = (text: string) => void;

// ---------- Storage: download, status, delete ----------

// The size the repository reports for a file (HEAD request, content-length), or null when it cannot be learned.
const repoSize = async (rel: string): Promise<number | null> => {
  try {
    const response = await fetch(BASE_URL + rel, { method: 'HEAD' });
    const length = Number(response.headers.get('content-length'));
    return response.ok && Number.isFinite(length) && length > 0 ? length : null;
  } catch {
    return null;
  }
};

// Downloads the files into the private file storage. It runs in the music worker (see music-worker.ts). Files already
// stored are skipped; the completion marker is written last.
export const downloadAceModel = async (onProgress: (progress: OnnxDownloadProgress) => void): Promise<void> => {
  for (const rel of ACE_REQUIRED_FILES) {
    const stored = await storedFile(rel);
    if (stored) {
      // A stored copy whose size differs from the repository's is stale or cut off: delete it and download it again.
      const expected = await repoSize(rel);
      if (expected === null || expected === stored.size) continue;
      console.error(`[diag] ${rel}: stored size ${stored.size}, repository size ${expected}; downloading again`);
      await removeStored(rel);
    }
    const response = await fetch(BASE_URL + rel);
    if (!response.ok || !response.body) throw new Error(`Cannot download ${rel} (HTTP ${response.status})`);
    const total = Number(response.headers.get('content-length') ?? 0);
    const writer = await createStoredWriter(rel);
    const reader = response.body.getReader();
    let loaded = 0;
    let reported = 0;
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        await writer.write(value);
        loaded += value.byteLength;
        if (loaded - reported >= REPORT_EVERY) {
          reported = loaded;
          onProgress({ file: rel, loaded, total: Math.max(total, loaded) });
        }
      }
      onProgress({ file: rel, loaded, total: Math.max(total, loaded) });
      await writer.close();
    } catch (error) {
      await writer.abort().catch(() => {});
      throw error;
    }
  }
  const marker = await createStoredWriter(COMPLETE_PATH);
  await marker.write(JSON.stringify({ files: ACE_REQUIRED_FILES, at: new Date().toISOString() }));
  await marker.close();
};

// True once downloadAceModel() has finished for every file.
export const aceModelStored = (): Promise<boolean> => hasStored(COMPLETE_PATH);

// Checks the stored files against the repository's hashes. Models menu shows the result.
// Files left over from an older version of the model (not in the required list, and not the app's own local/ files) are
// removed from the browser's storage first, so that they do not fail the check and do not keep taking disk space.
export const verifyAceModel = async (): Promise<VerifyResult> => {
  const stored = await listStored();
  const required = new Set(ACE_REQUIRED_FILES);
  for (const path of stored) {
    if (path.startsWith('local/') || required.has(path)) continue;
    console.error(`[diag] removing leftover stored file ${path}`);
    await removeStored(path);
  }
  return verifyStoredRepo(ACE_REPO, ACE_REQUIRED_FILES, stored.filter((path) => required.has(path) || path.startsWith('local/')), storedFile);
};

export const clearAceModel = (): Promise<void> => removeAllStored();

// ---------- Engine ----------

const yieldToPaint = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

const configureOrt = (): void => {
  // The WebGPU runtime loads its own wasm and loader from here (the two files are copied into public/ort).
  // Each file name maps to its own address, because the runtime's loader would otherwise resolve them next to the bundle.
  const names = [
    'ort-wasm-simd-threaded.asyncify.mjs',
    'ort-wasm-simd-threaded.asyncify.wasm',
    'ort-wasm-simd-threaded.jsep.mjs',
    'ort-wasm-simd-threaded.jsep.wasm',
  ];
  ort.env.wasm.wasmPaths = Object.fromEntries(names.map((name) => [name, `${import.meta.env.BASE_URL}ort/${name}`]));
  const isolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
  // GitHub Pages sends no COOP/COEP headers, so threads are usually unavailable.
  ort.env.wasm.numThreads = isolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
};

const readBlob = async (rel: string): Promise<Blob> => {
  const file = await storedFile(rel);
  if (!file) throw new Error(`${rel} is not downloaded yet`);
  return file;
};

const gpuAvailable = (): boolean => typeof navigator !== 'undefined' && 'gpu' in navigator;

// A graph plus its external weights, when the export has them (the VAE decoder has none). The weights file is named
// by the graph; by default it is the graph's file name with ".data" added.
const describeError = (error: unknown): string => {
  if (error instanceof Error) return `${error.name}: ${error.message}`;
  if (typeof error === 'number') return `wasm exception ptr ${error}`;
  return String(error);
};

const READ_SLICE = 256 * 1024 * 1024;

// Reads a stored file into one array, 256 MiB at a time, one slice after another. A NotReadableError on a slice is logged,
// the file handle is fetched again and that slice is retried once.
const readSliced = async (path: string, first: Blob): Promise<Uint8Array> => {
  let file: Blob = first;
  const data = new Uint8Array(file.size);
  const started = performance.now();
  console.error(`[diag] read start ${path} size=${file.size}`);
  for (let from = 0; from < data.length; from += READ_SLICE) {
    const to = Math.min(from + READ_SLICE, data.length);
    const sliceStarted = performance.now();
    for (let attempt = 0; ; attempt++) {
      try {
        data.set(new Uint8Array(await file.slice(from, to).arrayBuffer()), from);
        break;
      } catch (error) {
        console.error(`[diag] read failed ${path} offset=${from}-${to} attempt=${attempt}: ${describeError(error)}`);
        if (attempt > 0 || !(error instanceof Error && error.name === 'NotReadableError')) throw error;
        const again = await storedFile(path);
        if (!again) throw new Error(`${path} is not downloaded yet`);
        file = again;
      }
    }
    console.error(`[diag] read slice ${path} ${from}-${to} in ${Math.round(performance.now() - sliceStarted)} ms`);
  }
  console.error(`[diag] read end ${path} in ${Math.round(performance.now() - started)} ms`);
  return data;
};

const readBytes = async (path: string): Promise<Uint8Array> => readSliced(path, await readBlob(path));

const loadSession = async (
  rel: string,
  providers: string[] = ['wasm'],
  weightsNames: string[] | null = null,
): Promise<ort.InferenceSession> => {
  const graph = await readBytes(rel);
  const externalData: { path: string; data: Uint8Array }[] = [];
  const folder = rel.slice(0, rel.lastIndexOf('/') + 1);
  if (weightsNames !== null) {
    // Named weights: each must be stored.
    for (const name of weightsNames) externalData.push({ path: name, data: await readBytes(folder + name) });
  } else {
    // Default: the graph's own ".data" file, when the export has one (the VAE and the hints graph have none).
    const name = rel.split('/').pop() + '.data';
    const data = await storedFile(folder + name);
    if (data) externalData.push({ path: name, data: await readSliced(folder + name, data) });
  }
  console.error(
    `[diag] loadSession ${rel} providers=${providers.join(',')} graph=${graph.length} parts=` +
      externalData.map((part) => `${part.path}:${part.data.length}`).join(','),
  );
  console.error(`[diag] create start ${rel}`);
  const started = performance.now();
  try {
    const session = await ort.InferenceSession.create(graph, { executionProviders: providers, graphOptimizationLevel: 'basic', externalData });
    console.error(`[diag] create ok ${rel} in ${Math.round(performance.now() - started)} ms`);
    return session;
  } catch (error) {
    console.error(`[diag] create failed ${rel} after ${Math.round(performance.now() - started)} ms: ${describeError(error)}`);
    throw error;
  }
};

// The GPU session when WebGPU exists and the graph loads on it, otherwise the same graph on the CPU (WASM) path.
// cpuRel is the CPU graph to use instead when the GPU one does not load (the int8 DiT); null means the same graph.
const loadWithFallback = async (
  gpuRel: string,
  gpuWeights: string[],
  cpuRel: string | null,
): Promise<{ session: ort.InferenceSession; onGpu: boolean }> => {
  let gpuReason = 'WebGPU is not available';
  if (gpuAvailable()) {
    try {
      return { session: await loadSession(gpuRel, ['webgpu', 'wasm'], gpuWeights), onGpu: true };
    } catch (error) {
      gpuReason = describeError(error);
      console.error(`[diag] GPU load of ${gpuRel} failed: ${gpuReason}`);
      // The graph did not load on the GPU: use the CPU path below.
    }
  }
  const cpuPath = cpuRel ?? gpuRel;
  console.error(`[diag] CPU load of ${cpuPath} starts`);
  try {
    const session = cpuRel === null ? await loadSession(gpuRel, ['wasm'], gpuWeights) : await loadSession(cpuRel, ['wasm']);
    return { session, onGpu: false };
  } catch (error) {
    throw new Error(`Cannot load ${gpuRel}. GPU: ${gpuReason}. CPU (${cpuPath}): ${describeError(error)}`);
  }
};

// Runs fn with a session and releases it afterwards, whether fn finishes or throws.
const withSession = async <T,>(
  rel: string,
  fn: (session: ort.InferenceSession) => Promise<T>,
  providers: string[] = ['wasm'],
): Promise<T> => {
  const session = await loadSession(rel, providers);
  try {
    return await fn(session);
  } finally {
    await session.release();
  }
};

// Keeps only the inputs a graph declares (the exports prune unused ones).
const pick = (session: ort.InferenceSession, feeds: Record<string, ort.Tensor>): Record<string, ort.Tensor> =>
  Object.fromEntries(Object.entries(feeds).filter(([name]) => session.inputNames.includes(name)));

const lyricEmbeddings = async (ids: number[]): Promise<Float32Array> => {
  const table = await readBlob('browser/embed_tokens_fp16.bin');
  const out = new Float32Array(ids.length * EMBED_DIM);
  for (let i = 0; i < ids.length; i++) {
    const start = (ids[i] ?? 0) * EMBED_DIM * 2;
    const row = new Uint16Array(await table.slice(start, start + EMBED_DIM * 2).arrayBuffer());
    for (let j = 0; j < EMBED_DIM; j++) out[i * EMBED_DIM + j] = halfToFloat(row[j] ?? 0);
  }
  return out;
};

// The clip length follows the text (see chooseSeconds). The style text states the length, so it is tokenized per length.
const plan = (
  tokenizer: PreTrainedTokenizer,
  caption: string,
  lyrics: string,
  requested: number,
): { seconds: number; textIds: number[]; lyricIds: number[] } => {
  const lyricIds = tokenizer.encode(lyricText(lyrics));
  const styleIds = new Map<number, number[]>();
  const styleTokens = (seconds: number): number => {
    const ids = tokenizer.encode(promptText(caption, seconds));
    styleIds.set(seconds, ids);
    return ids.length;
  };
  const seconds = chooseSeconds(styleTokens, lyricIds.length, requested);
  return { seconds, textIds: styleIds.get(seconds) ?? [], lyricIds };
};

// The LM hints for a clip: codes at 5 Hz (indices, not tokens) to latents at 25 Hz, shape [1, 5N, 64], as
// _decode_audio_codes_to_latents does. The graph is run once and released before the DiT is loaded.
// The hints graph takes exactly HINT_WINDOW codes (30 s at 5 Hz). Longer lists are run window by window and joined; the
// last window is padded with its own last code and the padding is cut from the hints.
const HINT_WINDOW = 150;
const hintsFromCodes = async (codes: number[]): Promise<Float32Array> => {
  const session = await loadSession(HINTS_GRAPH, ['wasm']);
  const inputName = session.inputNames[0] ?? 'codes';
  const outputName = session.outputNames[0] ?? '';
  const parts: Float32Array[] = [];
  try {
    for (let start = 0; start < codes.length; start += HINT_WINDOW) {
      const real = codes.slice(start, start + HINT_WINDOW);
      const last = real[real.length - 1] ?? 0;
      const window = real.length === HINT_WINDOW ? real : [...real, ...Array<number>(HINT_WINDOW - real.length).fill(last)];
      const out = await session.run({
        [inputName]: new ort.Tensor('int64', BigInt64Array.from(window, (c) => BigInt(c)), [1, HINT_WINDOW, 1]),
      });
      const all = (out[outputName] as ort.Tensor).data as Float32Array;
      // Five hint frames per code, LATENT_DIM values each: keep only the frames of the real codes.
      parts.push(all.slice(0, real.length * 5 * LATENT_DIM));
    }
  } finally {
    await session.release();
  }
  const hints = new Float32Array(parts.reduce((sum, part) => sum + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    hints.set(part, offset);
    offset += part.length;
  }
  return hints;
};

// Fits the hints to the clip length the way _prepare_precomputed_lm_hints does: a shorter hint sequence is padded with
// the first silence latents, a longer one is cropped.
const fitHints = (hints: Float32Array, frames: number, silence: Float32Array): Float32Array => {
  const have = Math.min(frames, hints.length / LATENT_DIM);
  const out = new Float32Array(frames * LATENT_DIM);
  out.set(hints.subarray(0, have * LATENT_DIM), 0);
  for (let i = have; i < frames; i++) {
    out.set(silence.subarray((i - have) * LATENT_DIM, (i - have + 1) * LATENT_DIM), i * LATENT_DIM);
  }
  return out;
};

// mean, std, max|x| and the count of NaN or infinite values, for the [diag] lines.
const tensorStats = (a: Float32Array): string => {
  let sum = 0;
  let sumSq = 0;
  let maxAbs = 0;
  let bad = 0;
  for (let i = 0; i < a.length; i++) {
    const v = a[i] ?? 0;
    if (!Number.isFinite(v)) {
      bad++;
      continue;
    }
    sum += v;
    sumSq += v * v;
    if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
  }
  const n = Math.max(1, a.length - bad);
  const mean = sum / n;
  const std = Math.sqrt(Math.max(0, sumSq / n - mean * mean));
  return `mean=${mean.toFixed(4)} std=${std.toFixed(4)} max=${maxAbs.toFixed(3)} nonfinite=${bad}`;
};

// One pass of the DiT over the steps given. With hints, the context is the hints (the Python path sets is_covers, so
// src_latents become the hints); without them it is silence. Returns the latents after the last step.
const sampleLatents = async (
  cond: { encH: ort.Tensor; encM: ort.Tensor },
  frames: number,
  silence: Float32Array,
  seed: number,
  onStep: (step: number, total: number) => void,
  hints: Float32Array | null = null,
  steps: number[] = STEPS,
  initialNoise?: Float32Array,
): Promise<Float32Array> => {
  const loaded = await loadWithFallback(DIT_FP16, DIT_FP16_WEIGHTS, DIT_INT8).catch((error: unknown) => {
    console.error(`[diag] DiT session create failed: ${describeError(error)}`);
    throw error;
  });
  let dit = loaded.session;
  let ditOnGpu = loaded.onGpu;
  console.error(`[diag] DiT session created, onGpu=${ditOnGpu}`);
  const source = hints ?? silence;
  const context = new Float32Array(frames * 128);
  for (let i = 0; i < frames; i++) {
    context.set(source.subarray(i * LATENT_DIM, (i + 1) * LATENT_DIM), i * 128);
    context.fill(1, i * 128 + LATENT_DIM, i * 128 + 128);
  }
  const ones = new Float32Array(frames).fill(1);
  // The starting noise, rebuilt from the seed on every (re)start.
  const noise = (): Float32Array => {
    if (initialNoise) return initialNoise.slice();
    const normal = seededNormal(seed);
    const start = new Float32Array(frames * LATENT_DIM);
    for (let i = 0; i < start.length; i++) start[i] = normal();
    return start;
  };
  try {
    let x = noise();
    for (let i = 0; i < steps.length; i++) {
      const t = steps[i] ?? 0;
      const feeds = pick(dit, {
        hidden_states: new ort.Tensor('float32', x, [1, frames, LATENT_DIM]),
        timestep: new ort.Tensor('float32', new Float32Array([t]), [1]),
        encoder_hidden_states: cond.encH,
        context_latents: new ort.Tensor('float32', context, [1, frames, 128]),
        encoder_attention_mask: cond.encM,
        attention_mask: new ort.Tensor('float32', ones, [1, frames]),
      });
      if (i === 0) console.error('[diag] DiT first step run start');
      let result: ort.InferenceSession.OnnxValueMapType;
      try {
        result = await dit.run(feeds);
      } catch (error) {
        console.error(`[diag] DiT run failed at step ${i} of ${steps.length}: ${describeError(error)}`);
        if (i !== 0 || !ditOnGpu) throw error;
        // The first step failed on the GPU: release it and start again from step 0 on the CPU int8 graph.
        console.error(`[diag] DiT: webgpu run failed (${describeError(error)}), using wasm int8`);
        await dit.release();
        try {
          dit = await loadSession(DIT_INT8, ['wasm']);
        } catch (cpuError) {
          // The GPU session is already released; hand the finally block a session it can release safely.
          throw new Error(`DiT GPU run failed: ${describeError(error)}. CPU load: ${describeError(cpuError)}`);
        }
        ditOnGpu = false;
        x = noise();
        i = -1;
        continue;
      }
      if (i === 0) console.error('[diag] DiT first step run done');
      const out = (result[dit.outputNames[0] ?? ''] as ort.Tensor).data as Float32Array;
      const next = i === steps.length - 1 ? 0 : (steps[i + 1] ?? 0);
      const dt = t - next;
      if (i === 0 || i === steps.length - 1) {
        console.error(`[diag] DiT step ${i} v ${tensorStats(out)}`);
        console.error(`[diag] DiT step ${i} x(before) ${tensorStats(x)}`);
      }
      for (let j = 0; j < x.length; j++) x[j] = (x[j] ?? 0) - (out[j] ?? 0) * dt;
      if (i === 0 || i === steps.length - 1) console.error(`[diag] DiT step ${i} x(after) ${tensorStats(x)}`);
      onStep(i + 1, steps.length);
      await yieldToPaint();
    }
    return x;
  } finally {
    await dit.release().catch(() => {});
  }
};

const decodeLatents = async (x: Float32Array, frames: number): Promise<Float32Array[]> => {
  // Channel-first layout for the decoder, then windows of WINDOW frames joined in order.
  const latents = new Float32Array(LATENT_DIM * frames);
  for (let i = 0; i < frames; i++) for (let c = 0; c < LATENT_DIM; c++) latents[c * frames + i] = x[i * LATENT_DIM + c] ?? 0;
  const left: Float32Array[] = [];
  const right: Float32Array[] = [];
  await withSession('vae/vae_decoder.onnx', async (vae) => {
  for (let s = 0; s < frames; s += WINDOW) {
    const len = Math.min(WINDOW, frames - s);
    // Each window is decoded with CONTEXT extra frames on both sides, and only its own part is kept. Without the
    // context, every window edge is decoded on its own and the joins click.
    const from = Math.max(0, s - CONTEXT);
    const to = Math.min(frames, s + len + CONTEXT);
    const pieceLen = to - from;
    const piece = new Float32Array(LATENT_DIM * pieceLen);
    for (let c = 0; c < LATENT_DIM; c++) piece.set(latents.subarray(c * frames + from, c * frames + to), c * pieceLen);
    const out = await vae.run({ latents: new ort.Tensor('float32', piece, [1, LATENT_DIM, pieceLen]) });
    const audio = (out[vae.outputNames[0] ?? ''] as ort.Tensor).data as Float32Array;
    const n = audio.length / 2; // samples per channel for the whole piece
    const hop = n / pieceLen; // samples per latent frame
    const skip = (s - from) * hop;
    const keep = len * hop;
    left.push(audio.slice(skip, skip + keep));
    right.push(audio.slice(n + skip, n + skip + keep));
    await yieldToPaint();
  }
  });
  const join = (parts: Float32Array[]): Float32Array => {
    const all = new Float32Array(parts.reduce((sum, p) => sum + p.length, 0));
    let at = 0;
    for (const p of parts) {
      all.set(p, at);
      at += p.length;
    }
    return all;
  };
  return [join(left), join(right)];
};

// The DiT's conditioning for a text and lyrics: the clip length, the silence head and the encoder outputs.
const conditioningFor = async (
  caption: string,
  lyrics: string,
  requestedSeconds: number,
  onStage: AceStage,
): Promise<{ seconds: number; frames: number; silence: Float32Array; cond: { encH: ort.Tensor; encM: ort.Tensor } }> => {
  onStage('Music: reading the style and lyrics');
  const tokenizer = new PreTrainedTokenizer(
    JSON.parse(await (await readBlob('tokenizer/tokenizer.json')).text()),
    JSON.parse(await (await readBlob('tokenizer/tokenizer_config.json')).text()),
  );
  const { seconds, textIds, lyricIds } = plan(tokenizer, caption, lyrics, requestedSeconds);
  const frames = seconds * FRAMES_PER_SECOND;

  onStage('Music: reading the words');
  const silence = new Float32Array(await (await readBlob('browser/silence_head_3000_fp32.bin')).arrayBuffer());
  const lyricEmb = await lyricEmbeddings(lyricIds);

  onStage('Music: understanding the style (text encoder)');
  const textHidden = await withSession('encoders/qwen3_embedding_fp16.onnx', async (qwen) => {
    const qOut = await qwen.run(
      pick(qwen, {
        input_ids: new ort.Tensor('int64', BigInt64Array.from(textIds.map(BigInt)), [1, textIds.length]),
        attention_mask: new ort.Tensor('int64', BigInt64Array.from(textIds.map(() => 1n)), [1, textIds.length]),
      }),
    );
    const textH = qOut[qwen.outputNames[0] ?? ''] as ort.Tensor;
    return new Float32Array(textH.data as Float32Array);
  });

  onStage('Music: combining the style and the lyrics');
  const L1 = textIds.length;
  const L2 = lyricIds.length;
  const cond2 = await withSession('encoders/condition_encoder_int8.onnx', async (cond) => {
    const cOut = await cond.run(
      pick(cond, {
        text_hidden_states: new ort.Tensor('float32', textHidden, [1, L1, EMBED_DIM]),
        text_attention_mask: new ort.Tensor('float32', new Float32Array(L1).fill(1), [1, L1]),
        lyric_hidden_states: new ort.Tensor('float32', lyricEmb, [1, L2, EMBED_DIM]),
        lyric_attention_mask: new ort.Tensor('float32', new Float32Array(L2).fill(1), [1, L2]),
        refer_audio: new ort.Tensor('float32', silence.slice(0, REFER_FRAMES * LATENT_DIM), [1, REFER_FRAMES, LATENT_DIM]),
        refer_order: new ort.Tensor('int64', new BigInt64Array([0n]), [1]),
      }),
    );
    return { encH: cOut[cond.outputNames[0] ?? ''] as ort.Tensor, encM: cOut[cond.outputNames[1] ?? ''] as ort.Tensor };
  });
  return { seconds, frames, silence, cond: cond2 };
};

// The LM's two prompts, as build_formatted_prompt_with_cot writes them for the codes phase. The conditional prompt holds
// the caption, the lyrics and the metadata block. The unconditional one holds the negative prompt (NO USER INPUT) and an
// empty reasoning block. Both end with the reasoning and a blank line, so the codes come next.
const lmPrompts = (
  tokenizer: PreTrainedTokenizer,
  template: string,
  caption: string,
  lyrics: string,
  seconds: number,
): { cond: number[]; uncond: number[] } => {
  const system = { role: 'system', content: `# Instruction\n${LM_INSTRUCTION}\n\n` };
  const options = { tokenize: false, add_generation_prompt: true, chat_template: template };
  const cot = formatMetadataCot({
    bpm: LM_BPM,
    caption,
    duration: seconds,
    keyscale: LM_KEY,
    language: 'en',
    timesignature: LM_TIME_SIGNATURE,
  });
  const condText =
    (tokenizer.apply_chat_template([system, { role: 'user', content: `# Caption\n${caption}\n\n# Lyric\n${lyrics}\n` }], options) as string) +
    cot +
    '\n\n';
  const uncondText =
    (tokenizer.apply_chat_template([system, { role: 'user', content: 'NO USER INPUT' }], options) as string) +
    '<think>\n\n</think>\n\n';
  return { cond: tokenizer.encode(condText), uncond: tokenizer.encode(uncondText) };
};

// The 5Hz codes for a clip: the LM writes them with classifier-free guidance (LM_CFG_SCALE), constrained to the clip
// length, and the session is released before the hints and the DiT are loaded.
export const codesFor = async (
  caption: string,
  lyrics: string,
  seconds: number,
  onStage: AceStage,
  seed: number,
): Promise<number[]> => {
  onStage('Music: planning the sound (5Hz language model)');
  const tokenizer = new PreTrainedTokenizer(
    JSON.parse(await (await readBlob(LM_TOKENIZER)).text()),
    JSON.parse(await (await readBlob(LM_TOKENIZER_CONFIG)).text()),
  );
  const template = await (await readBlob(LM_CHAT_TEMPLATE)).text();
  const { cond, uncond } = lmPrompts(tokenizer, template, caption, lyrics, seconds);
  const target = targetCodesFor(seconds);
  const { session, onGpu } = await loadWithFallback(LM_GRAPH, LM_WEIGHTS, null);
  console.error(`[diag] LM session loaded, onGpu=${onGpu}`);
  try {
    const { tokens } = await generateCodesGuided(ort, session as unknown as Lm5hzSession, cond, uncond, {
      scale: LM_CFG_SCALE,
      temperature: LM_TEMPERATURE,
      topK: 0,
      topP: LM_TOP_P,
      maxNew: target + 2,
      rand: mulberry32(seed),
      constraint: codesConstraint(target),
      onToken: (_token, step) => {
        if (step % 25 === 0) console.error(`[diag] LM step ${step}`);
        if (step % 25 === 0) onStage(`Music: planning the sound, ${step} of ${target} codes`);
      },
    }).catch((error: unknown) => {
      console.error(`[diag] generateCodesGuided failed: typeof=${typeof error} value=${String(error)}`);
      throw error;
    });
    console.error('[diag] LM generation finished');
    const codes: number[] = [];
    for (const token of tokens) {
      if (token === LM5HZ.eosId) break;
      const code = tokenToCode(token);
      if (code !== null) codes.push(code);
    }
    return codes;
  } finally {
    await session.release();
  }
};

// The LM hints for the codes, or null when the LM did not run (the context is then silence).
const hintsFor = async (
  codes: number[] | null,
  frames: number,
  silence: Float32Array,
  onStage: AceStage,
): Promise<Float32Array | null> => {
  if (!codes || codes.length === 0) return null;
  onStage('Music: turning the LM codes into hints');
  return fitHints(await hintsFromCodes(codes), frames, silence);
};

// Makes a clip from a style text and lyrics. Returns the WAV and the clip length in seconds. With codes from the 5Hz LM,
// the DiT context is the LM hints instead of silence.
export const generateAceMusic = async (
  caption: string,
  lyrics: string,
  requestedSeconds: number,
  onStage: AceStage,
  onStep: (step: number, total: number) => void,
  seed: number = Math.floor(Math.random() * 2 ** 31),
  codes: number[] | null = null,
  initialNoise?: Float32Array,
): Promise<{ blob: Blob; seconds: number }> => {
  if (!(await aceModelStored())) throw new Error('The music model is not downloaded yet');
  configureOrt();

  const { seconds, frames, silence, cond } = await conditioningFor(caption, lyrics, requestedSeconds, onStage);
  const codesUsed = codes ?? (await codesFor(caption, lyrics, seconds, onStage, seed));
  console.error('[diag] hints start');
  const hints = await hintsFor(codesUsed, frames, silence, onStage).catch((error: unknown) => {
    console.error(`[diag] hints failed: typeof=${typeof error} value=${String(error)}`);
    throw error;
  });
  console.error('[diag] hints done');

  onStage(`Music: making ${seconds} s of sound, step by step`);
  const latents = await sampleLatents(cond, frames, silence, seed, onStep, hints, STEPS, initialNoise).catch((error: unknown) => {
    console.error(`[diag] DiT failed: typeof=${typeof error} value=${String(error)}`);
    throw error;
  });
  console.error('[diag] DiT done');

  onStage('Music: decoding the sound');
  const channels = await decodeLatents(latents, frames);

  onStage('Music: writing the WAV file');
  await yieldToPaint();
  return { blob: encodeWav(channels, RATE), seconds };
};

// Check for stage 4 (docs/5hz-port.md): one DiT step at t = 1 from the same noise, with the hints or the silence context.
// The step's result is x0 = x - v, the clean latents the DiT predicts.
export const ditFirstStepX0 = async (
  caption: string,
  lyrics: string,
  requestedSeconds: number,
  seed: number,
  codes: number[] | null,
  initialNoise?: Float32Array,
): Promise<{ seconds: number; x0: Float32Array; hints: Float32Array | null }> => {
  if (!(await aceModelStored())) throw new Error('The music model is not downloaded yet');
  configureOrt();
  const noop = (): void => {};
  const { seconds, frames, silence, cond } = await conditioningFor(caption, lyrics, requestedSeconds, noop);
  const codesUsed = codes ?? (await codesFor(caption, lyrics, seconds, noop, seed));
  const hints = await hintsFor(codesUsed, frames, silence, noop);
  const x0 = await sampleLatents(cond, frames, silence, seed, noop, hints, [1.0], initialNoise);
  return { seconds, x0, hints };
};

// The VAE decoder, the DiT and the encoders are released after each stage, so there is nothing to unload between clips.
export const unloadAceEngine = async (): Promise<void> => {};
