// Music made in the browser: Stable Audio 3 Small, ported to ONNX Runtime Web from the community bundle
// lsb/stable-audio-3-small-music-onnx (int4 weights, about 640 MB, Stability AI Community License).
// The weights are downloaded only after the person ticks the consent box, kept in Cache Storage, and can be deleted.
// The pipeline follows the Python reference: T5Gemma text encoder -> duration embedding -> pingpong sampler with an
// 8-step LogSNR schedule -> audio decoder, then clip, trim and write a 16-bit stereo WAV at 44.1 kHz.

import * as ort from 'onnxruntime-web/wasm';
import { PreTrainedTokenizer } from '@huggingface/transformers';
import { createModelLoader } from './model-loader';

export const ONNX_REPO = 'lsb/stable-audio-3-small-music-onnx';
const BASE_URL = `https://huggingface.co/${ONNX_REPO}/resolve/main/`;
export const ONNX_CACHE_NAME = 'sa3-small-onnx-v1';
const COMPLETE_KEY = `${BASE_URL}__sa3_complete__.json`;

const RATE = 44100;
const LATENT_CH = 256;
const COND_LEN = 256;
const DIM = 768;
const CHANNELS = 2;
const ALIGN = 8192; // latent length is ceil((seconds + 6) * RATE / ALIGN) * 2
const DECODE_HOP = 4096; // samples per latent frame at the decoder output
const STEPS = 8;
const ANCHOR_LOGSNR = -6.2;
const LOGSNR_END = 2.0;

const MODEL_NAMES = ['text_encoder_q4', 'dit_q4', 'decoder_q4', 'number_conditioner'] as const;
type ModelName = (typeof MODEL_NAMES)[number];
// Manifests list the external weight files of each graph: onnx/<name>_chunks.json.
const MANIFEST_NAMES: Record<ModelName, string> = {
  text_encoder_q4: 'text_encoder_q4_chunks.json',
  dit_q4: 'dit_q4_chunks.json',
  decoder_q4: 'decoder_q4_chunks.json',
  number_conditioner: 'number_conditioner_chunks.json',
};
const TOKENIZER_FILES = ['tokenizer/tokenizer.json', 'tokenizer/tokenizer_config.json'];

// Where a file's bytes come from: the cache in the browser, the disk in the test harness.
export type ByteSource = Blob | Uint8Array;
export type ReadFile = (relPath: string) => Promise<ByteSource>;

export interface OnnxDownloadProgress {
  file: string;
  loaded: number;
  total: number;
}

export interface OnnxEngine {
  tokenizer: PreTrainedTokenizer;
  textEncoder: ort.InferenceSession;
  numberConditioner: ort.InferenceSession;
  dit: ort.InferenceSession;
  decoder: ort.InferenceSession;
}

// Every stage of loading and generating is reported here, so the page can show what is happening.
let stage: (text: string) => void = () => {};
export const onMusicStage = (fn: (text: string) => void): void => {
  stage = fn;
};

// Lets the event loop run between heavy steps, so messages to the page keep flowing (the engine runs in a worker).
const yieldToPaint = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

// Frees the engine's sessions. Called inside the music worker, which is where the engine lives.
export const unloadMusicEngine = (): Promise<void> => musicLoader.unload();

// The music engine has its own loader: built once from the cached weights, freed on its own, and it shares no state
// with the speech or language models. Creating the sessions is the heavy step, so the engine is kept until unloaded.
const musicLoader = createModelLoader<OnnxEngine>(
  'music',
  async () => {
    const cache = await openCache();
    const read: ReadFile = async (rel) => {
      const hit = await cache.match(BASE_URL + rel);
      if (!hit) throw new Error(`${rel} is not downloaded yet`);
      return hit.blob();
    };
    return createOnnxEngine(read);
  },
  async (engine) => {
    for (const session of [engine.textEncoder, engine.numberConditioner, engine.dit, engine.decoder]) {
      await session.release();
    }
  },
);

const configureOrt = (): void => {
  const isolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
  // GitHub Pages sends no COOP/COEP headers, so SharedArrayBuffer (and with it threads) is usually unavailable.
  ort.env.wasm.numThreads = isolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
};

// ---------- Cache Storage: download, status, delete ----------

const openCache = async (): Promise<Cache> => {
  if (typeof caches === 'undefined') throw new Error('Cache Storage is not available in this browser');
  return caches.open(ONNX_CACHE_NAME);
};

// The onnx/*_chunks.json manifests name the external weight files; their sizes are known before any download.
const fetchManifests = async (): Promise<{ chunkNames: string[]; chunkBytes: number }> => {
  const chunkNames: string[] = [];
  let chunkBytes = 0;
  for (const name of MODEL_NAMES) {
    const response = await fetch(`${BASE_URL}onnx/${MANIFEST_NAMES[name]}`);
    if (!response.ok) throw new Error(`Cannot read the manifest of ${name} (HTTP ${response.status})`);
    const manifest = (await response.json()) as { chunks?: { name: string; size: number }[] };
    for (const chunk of manifest.chunks ?? []) {
      chunkNames.push(`onnx/${chunk.name}`);
      chunkBytes += chunk.size;
    }
  }
  return { chunkNames, chunkBytes };
};

// Downloads the model into Cache Storage. Call only after the person has ticked the consent box.
// Files already cached are skipped; a file is stored only once it is complete.
export const downloadOnnxModel = async (onProgress: (progress: OnnxDownloadProgress) => void): Promise<void> => {
  const cache = await openCache();
  const { chunkNames, chunkBytes } = await fetchManifests();
  // The small files come first; their sizes add to the chunk total as they arrive.
  // The manifests are read by the engine from the cache, so they are stored with the small files.
  const manifestFiles = MODEL_NAMES.map((name) => `onnx/${MANIFEST_NAMES[name]}`);
  const smallFiles = [...MODEL_NAMES.map((name) => `onnx/${name}.onnx`), ...manifestFiles, ...TOKENIZER_FILES];
  let smallBytes = 0;
  let done = 0;
  const totalNow = (): number => chunkBytes + smallBytes;

  for (const rel of [...smallFiles, ...chunkNames]) {
    const url = BASE_URL + rel;
    const isChunk = chunkNames.includes(rel);
    const hit = await cache.match(url);
    if (hit) {
      const size = Number(hit.headers.get('x-sa3-size') ?? 0);
      done += size;
      if (!isChunk) smallBytes += size;
      continue;
    }
    const response = await fetch(url);
    if (!response.ok || !response.body) throw new Error(`Cannot download ${rel} (HTTP ${response.status})`);
    const reader = response.body.getReader();
    const parts: Uint8Array[] = [];
    let fileLoaded = 0;
    for (;;) {
      const { done: finished, value } = await reader.read();
      if (finished) break;
      parts.push(value);
      fileLoaded += value.byteLength;
      onProgress({ file: rel, loaded: done + fileLoaded, total: Math.max(totalNow(), done + fileLoaded) });
    }
    const blob = new Blob(parts as BlobPart[]);
    await cache.put(
      url,
      new Response(blob, { headers: { 'x-sa3-size': String(blob.size), 'content-type': 'application/octet-stream' } }),
    );
    done += blob.size;
    if (!isChunk) smallBytes += blob.size;
    onProgress({ file: rel, loaded: done, total: Math.max(totalNow(), done) });
  }
  await cache.put(
    COMPLETE_KEY,
    new Response(JSON.stringify({ files: [...smallFiles, ...chunkNames], at: new Date().toISOString() })),
  );
  await musicLoader.unload();
};

// True once downloadOnnxModel() has finished for every file.
export const onnxModelStored = async (): Promise<boolean> => {
  if (typeof caches === 'undefined') return false;
  const cache = await openCache();
  return (await cache.match(COMPLETE_KEY)) !== undefined;
};

// Deletes the cached weights and frees the sessions loaded from them.
export const clearOnnxModel = async (): Promise<void> => {
  await musicLoader.unload();
  if (typeof caches !== 'undefined') await caches.delete(ONNX_CACHE_NAME);
};

// ---------- Sessions and tokeniser ----------

const sourceToBuffer = async (source: ByteSource): Promise<Uint8Array> =>
  source instanceof Uint8Array ? source : new Uint8Array(await source.arrayBuffer());

const sourceToText = async (source: ByteSource): Promise<string> =>
  source instanceof Uint8Array ? new TextDecoder().decode(source) : source.text();

// Creates one graph's session. External weight files are handed over as Blobs (or Uint8Arrays in tests),
// under the path the graph uses for them (the chunk name from the manifest).
const createSession = async (read: ReadFile, name: ModelName): Promise<ort.InferenceSession> => {
  const graph = await sourceToBuffer(await read(`onnx/${name}.onnx`));
  const manifest = JSON.parse(await sourceToText(await read(`onnx/${MANIFEST_NAMES[name]}`))) as {
    chunks?: { name: string }[];
  };
  const externalData: { path: string; data: ByteSource }[] = [];
  for (const chunk of manifest.chunks ?? []) {
    externalData.push({ path: chunk.name, data: await read(`onnx/${chunk.name}`) });
  }
  return ort.InferenceSession.create(graph, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
    externalData,
  });
};

const createTokenizer = async (read: ReadFile): Promise<PreTrainedTokenizer> => {
  const [tokJson, cfgJson] = await Promise.all(TOKENIZER_FILES.map(async (rel) => sourceToText(await read(rel))));
  if (tokJson === undefined || cfgJson === undefined) throw new Error('Tokenizer files are missing');
  return new PreTrainedTokenizer(JSON.parse(tokJson), JSON.parse(cfgJson));
};

// Builds the engine from files read through `read`. Used by the browser (Cache Storage) and by the tests (disk).
export const createOnnxEngine = async (read: ReadFile): Promise<OnnxEngine> => {
  stage('Music: starting the engine (the first time takes a while)');
  await yieldToPaint();
  configureOrt();
  stage('Music: reading the tokenizer');
  const tokenizer = await createTokenizer(read);
  await yieldToPaint();
  stage('Music: loading the text encoder (1 of 4)');
  const textEncoder = await createSession(read, 'text_encoder_q4');
  await yieldToPaint();
  stage('Music: loading the duration encoder (2 of 4)');
  const numberConditioner = await createSession(read, 'number_conditioner');
  await yieldToPaint();
  stage('Music: loading the diffusion model (3 of 4)');
  const dit = await createSession(read, 'dit_q4');
  await yieldToPaint();
  stage('Music: loading the decoder (4 of 4)');
  const decoder = await createSession(read, 'decoder_q4');
  stage('Music: engine ready');
  return { tokenizer, textEncoder, numberConditioner, dit, decoder };
};

// ---------- Sampling ----------

// Tokens for the prompt: right-padded to 256, with an attention mask, as in the Python reference.
export const tokenizePrompt = (engine: OnnxEngine, prompt: string): { ids: BigInt64Array; mask: BigInt64Array } => {
  const all = engine.tokenizer.encode(prompt);
  const kept = all.slice(0, COND_LEN);
  const ids = new BigInt64Array(COND_LEN);
  const mask = new BigInt64Array(COND_LEN);
  kept.forEach((id, i) => {
    ids[i] = BigInt(id);
    mask[i] = 1n;
  });
  return { ids, mask };
};

export interface Conditioning {
  cross: Float32Array; // (1, 257, 768): 256 text tokens, then the duration embedding
  global: Float32Array; // (1, 768): the duration embedding
}

// Text and duration conditioning, the same numbers as the reference's `cross` and `global_embed`.
export const conditionOnPrompt = async (engine: OnnxEngine, prompt: string, seconds: number): Promise<Conditioning> => {
  const { ids, mask } = tokenizePrompt(engine, prompt);
  const textOut = await engine.textEncoder.run({
    input_ids: new ort.Tensor('int64', ids, [1, COND_LEN]),
    attention_mask: new ort.Tensor('int64', mask, [1, COND_LEN]),
  });
  const text = textOut['last_hidden_state']?.data as Float32Array | undefined;
  if (!text) throw new Error('Text encoder returned no hidden state');

  const durOut = await engine.numberConditioner.run({
    seconds: new ort.Tensor('float32', new Float32Array([seconds]), [1]),
  });
  const dur = durOut['embedding']?.data as Float32Array | undefined;
  if (!dur || dur.length !== DIM) throw new Error('Number conditioner returned an unexpected shape');

  const cross = new Float32Array((COND_LEN + 1) * DIM);
  cross.set(text.subarray(0, COND_LEN * DIM), 0);
  cross.set(dur.subarray(0, DIM), COND_LEN * DIM);
  return { cross, global: Float32Array.from(dur.subarray(0, DIM)) };
};

// Latent frames for a clip: the reference's T_lat = ceil((seconds + 6) * 44100 / 8192) * 2.
export const latentLength = (seconds: number): number => Math.ceil(((seconds + 6) * RATE) / ALIGN) * 2;

// LogSNR schedule from 1 to 0 over `steps` steps, as sigmas.
export const sigmaSchedule = (steps: number = STEPS): number[] => {
  const sigmas: number[] = [];
  for (let i = 0; i <= steps; i++) {
    const t = 1 - i / steps;
    const logsnr = LOGSNR_END - t * (LOGSNR_END - ANCHOR_LOGSNR);
    let sigma = 1 / (1 + Math.exp(logsnr));
    if (t <= 0) sigma = 0;
    if (t >= 1) sigma = 1;
    sigmas.push(sigma);
  }
  sigmas[0] = 1;
  return sigmas;
};

// Seeded standard normal noise: mulberry32 + Box-Muller. Not numpy's generator, so the same seed gives
// different (equally valid) noise than the Python reference.
export const seededNormal = (seed: number): (() => number) => {
  let state = seed >>> 0;
  const uniform = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const value = spare;
      spare = null;
      return value;
    }
    let u = 0;
    while (u === 0) u = uniform();
    const v = uniform();
    const radius = Math.sqrt(-2 * Math.log(u));
    spare = radius * Math.sin(2 * Math.PI * v);
    return radius * Math.cos(2 * Math.PI * v);
  };
};

const fillNormal = (out: Float32Array, normal: () => number): void => {
  for (let i = 0; i < out.length; i++) out[i] = normal();
};

// One DiT call: the velocity for the current latent x at sigma t.
export const denoiseStep = async (
  engine: OnnxEngine,
  x: Float32Array,
  t: number,
  cond: Conditioning,
  latentFrames: number,
): Promise<Float32Array> => {
  const out = await engine.dit.run({
    x: new ort.Tensor('float32', x, [1, LATENT_CH, latentFrames]),
    t: new ort.Tensor('float32', new Float32Array([t]), [1]),
    cross_attn_cond: new ort.Tensor('float32', cond.cross, [1, COND_LEN + 1, DIM]),
    global_embed: new ort.Tensor('float32', cond.global, [1, DIM]),
    local_add_cond: new ort.Tensor('float32', new Float32Array((COND_LEN + 1) * latentFrames), [
      1,
      COND_LEN + 1,
      latentFrames,
    ]),
    padding_mask: new ort.Tensor('bool', new Uint8Array(latentFrames).fill(1), [1, latentFrames]),
  });
  const v = out['out']?.data as Float32Array | undefined;
  if (!v) throw new Error('DiT returned no output');
  return Float32Array.from(v);
};

// The pingpong sampler: start from noise, then for each step predict the clean latent and re-noise it to the next sigma.
export const sampleLatents = async (
  engine: OnnxEngine,
  cond: Conditioning,
  latentFrames: number,
  seed: number,
  onStep: (step: number, total: number) => void,
  x0?: Float32Array,
): Promise<Float32Array> => {
  const sig = sigmaSchedule(STEPS);
  const normal = seededNormal(seed);
  const size = LATENT_CH * latentFrames;
  let x = new Float32Array(size);
  if (x0) x.set(x0);
  else fillNormal(x, normal);

  for (let i = 0; i < STEPS; i++) {
    const sigma = sig[i] ?? 0;
    const next = sig[i + 1] ?? 0;
    const v = await denoiseStep(engine, x, sigma, cond, latentFrames);
    const noise = new Float32Array(size);
    fillNormal(noise, normal);
    const nextX = new Float32Array(size);
    for (let k = 0; k < size; k++) {
      const denoised = (x[k] ?? 0) - sigma * (v[k] ?? 0);
      nextX[k] = (1 - next) * denoised + next * (noise[k] ?? 0);
    }
    x = nextX;
    onStep(i + 1, STEPS);
    await yieldToPaint();
  }
  return x;
};

// Decodes latents to stereo audio and returns the first `seconds` of each channel, clipped to [-1, 1].
export const decodeLatents = async (
  engine: OnnxEngine,
  latents: Float32Array,
  latentFrames: number,
  seconds: number,
): Promise<Float32Array[]> => {
  const out = await engine.decoder.run({
    latents: new ort.Tensor('float32', latents, [1, LATENT_CH, latentFrames]),
  });
  const audio = out['audio']?.data as Float32Array | undefined;
  const frames = latentFrames * DECODE_HOP;
  if (!audio || audio.length !== CHANNELS * frames) throw new Error('Decoder returned an unexpected shape');
  const n = Math.min(Math.floor(seconds * RATE), frames);
  const channels: Float32Array[] = [];
  for (let c = 0; c < CHANNELS; c++) {
    const channel = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const sample = audio[c * frames + i] ?? 0;
      channel[i] = Math.min(1, Math.max(-1, sample));
    }
    channels.push(channel);
  }
  return channels;
};

// 16-bit PCM WAV, interleaved, from float channels in [-1, 1].
export const encodeWav = (channels: Float32Array[], rate: number): Blob => {
  const count = channels[0]?.length ?? 0;
  const numChannels = channels.length;
  const dataBytes = count * numChannels * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);
  const writeText = (offset: number, text: string): void => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  };
  writeText(0, 'RIFF');
  view.setUint32(4, 36 + dataBytes, true);
  writeText(8, 'WAVE');
  writeText(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, numChannels, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * numChannels * 2, true);
  view.setUint16(32, numChannels * 2, true);
  view.setUint16(34, 16, true);
  writeText(36, 'data');
  view.setUint32(40, dataBytes, true);
  let offset = 44;
  for (let i = 0; i < count; i++) {
    for (const channel of channels) {
      const sample = Math.round((channel[i] ?? 0) * 32767);
      view.setInt16(offset, sample, true);
      offset += 2;
    }
  }
  return new Blob([buffer], { type: 'audio/wav' });
};

// Full run with an engine already built: conditioning, sampling, decoding, WAV.
export const generateWithEngine = async (
  engine: OnnxEngine,
  prompt: string,
  seconds: number,
  onStep: (step: number, total: number) => void,
  seed: number = Math.floor(Math.random() * 2 ** 31),
): Promise<Blob> => {
  stage(`Music: reading the prompt, ${seconds} s`);
  await yieldToPaint();
  const cond = await conditionOnPrompt(engine, prompt, seconds);
  const frames = latentLength(seconds);
  stage('Music: making the sound, step by step');
  const latents = await sampleLatents(engine, cond, frames, seed, onStep);
  stage('Music: decoding the sound');
  await yieldToPaint();
  const channels = await decodeLatents(engine, latents, frames, seconds);
  stage('Music: writing the WAV file');
  await yieldToPaint();
  return encodeWav(channels, RATE);
};

// The page's entry point: needs the weights in Cache Storage (see downloadOnnxModel).
export const generateOnnxMusic = async (
  prompt: string,
  seconds: number,
  onStep: (step: number, total: number) => void,
): Promise<Blob> => {
  if (!(await onnxModelStored())) throw new Error('The music model is not downloaded yet');
  const engine = await musicLoader.load();
  return generateWithEngine(engine, prompt, seconds, onStep);
};
