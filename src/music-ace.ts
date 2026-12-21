// Music made in the browser with ACE-Step 1.5 (turbo): int8 ONNX weights from julianvolodia/ace-step-1.5-onnx,
// about 4 GB, MIT licence. The weights are downloaded only after the person ticks Accept and Download in Models,
// kept in Cache Storage, and can be deleted. The pipeline follows the Python reference:
// Qwen3 text encoder -> condition encoder (style and lyrics) -> 8-step DiT -> VAE decoder -> 16-bit stereo WAV at 48 kHz.
// Each large model is loaded, used and released in turn, so they never sit in memory together.

import * as ort from 'onnxruntime-web/wasm';
import { PreTrainedTokenizer } from '@huggingface/transformers';
import { encodeWav, seededNormal } from './audio-tools';
import { chooseSeconds, FRAMES_PER_SECOND, halfToFloat, lyricText, promptText } from './ace-plan';

export interface OnnxDownloadProgress {
  file: string;
  loaded: number;
  total: number;
}

export const ACE_REPO = 'julianvolodia/ace-step-1.5-onnx';
export const ACE_CACHE_NAME = 'ace15-onnx-v1';
const BASE_URL = `https://huggingface.co/${ACE_REPO}/resolve/main/`;
// The completion marker lives under the app's own address: verifyCachedRepo treats every cached file under the
// repository's address as a file of the repository, and a marker there would fail the check.
const COMPLETE_KEY = `${location.origin}/__ace15_complete__.json`;

// Every file the engine reads. Models menu verifies these against the repository hashes.
export const ACE_REQUIRED_FILES = [
  'encoders/qwen3_embedding_int8.onnx',
  'encoders/qwen3_embedding_int8.onnx.data',
  'encoders/condition_encoder_int8.onnx',
  'encoders/condition_encoder_int8.onnx.data',
  'dit/dit_step_int8pc.onnx',
  'dit/dit_step_int8pc.onnx.data',
  'vae/vae_decoder.onnx',
  'browser/embed_tokens_fp16.bin',
  'browser/silence_head_3000_fp32.bin',
  'tokenizer/tokenizer.json',
  'tokenizer/tokenizer_config.json',
];

const RATE = 48000; // the VAE decoder works at 48 kHz, stereo
const EMBED_DIM = 1024;
const LATENT_DIM = 64;
const REFER_FRAMES = 750;
const WINDOW = 300; // latent frames decoded at once (12 s), to keep memory low
const CONTEXT = 25; // extra latent frames (1 s) decoded on each side of a window, so the joins are smooth
const STEPS = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3];

// Reports each stage, so the page can show what is happening.
export type AceStage = (text: string) => void;

// ---------- Cache Storage: download, status, delete ----------

const openCache = async (): Promise<Cache> => {
  if (typeof caches === 'undefined') throw new Error('Cache Storage is not available in this browser');
  return caches.open(ACE_CACHE_NAME);
};

// Downloads the files into Cache Storage. Call only after the person has accepted the model.
// Files already cached are skipped; the completion marker is written last.
export const downloadAceModel = async (onProgress: (progress: OnnxDownloadProgress) => void): Promise<void> => {
  const cache = await openCache();
  for (const rel of ACE_REQUIRED_FILES) {
    const url = BASE_URL + rel;
    if (await cache.match(url)) continue;
    const response = await fetch(url);
    if (!response.ok || !response.body) throw new Error(`Cannot download ${rel} (HTTP ${response.status})`);
    const total = Number(response.headers.get('content-length') ?? 0);
    const reader = response.body.getReader();
    const parts: Uint8Array[] = [];
    let loaded = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      loaded += value.byteLength;
      onProgress({ file: rel, loaded, total: Math.max(total, loaded) });
    }
    await cache.put(url, new Response(new Blob(parts as BlobPart[]), { headers: { 'content-type': 'application/octet-stream' } }));
  }
  await cache.put(COMPLETE_KEY, new Response(JSON.stringify({ files: ACE_REQUIRED_FILES, at: new Date().toISOString() })));
};

// True once downloadAceModel() has finished for every file.
export const aceModelStored = async (): Promise<boolean> => {
  if (typeof caches === 'undefined') return false;
  const cache = await openCache();
  return (await cache.match(COMPLETE_KEY)) !== undefined;
};

export const clearAceModel = async (): Promise<void> => {
  if (typeof caches === 'undefined') return;
  await caches.delete(ACE_CACHE_NAME);
};

// ---------- Engine ----------

const yieldToPaint = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

const configureOrt = (): void => {
  const isolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
  // GitHub Pages sends no COOP/COEP headers, so threads are usually unavailable.
  ort.env.wasm.numThreads = isolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
};

const readBlob = async (cache: Cache, rel: string): Promise<Blob> => {
  const hit = await cache.match(BASE_URL + rel);
  if (!hit) throw new Error(`${rel} is not downloaded yet`);
  return hit.blob();
};

// A graph plus its external weights, when the export has them (the VAE decoder has none).
const loadSession = async (cache: Cache, rel: string): Promise<ort.InferenceSession> => {
  const graph = new Uint8Array(await (await readBlob(cache, rel)).arrayBuffer());
  const externalData: { path: string; data: Blob }[] = [];
  const dataHit = await cache.match(BASE_URL + rel + '.data');
  if (dataHit) externalData.push({ path: rel.split('/').pop() + '.data', data: await dataHit.blob() });
  return ort.InferenceSession.create(graph, { executionProviders: ['wasm'], graphOptimizationLevel: 'basic', externalData });
};

// Keeps only the inputs a graph declares (the exports prune unused ones).
const pick = (session: ort.InferenceSession, feeds: Record<string, ort.Tensor>): Record<string, ort.Tensor> =>
  Object.fromEntries(Object.entries(feeds).filter(([name]) => session.inputNames.includes(name)));

const lyricEmbeddings = async (cache: Cache, ids: number[]): Promise<Float32Array> => {
  const table = await readBlob(cache, 'browser/embed_tokens_fp16.bin');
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

const sampleLatents = async (
  cache: Cache,
  cond: { encH: ort.Tensor; encM: ort.Tensor },
  frames: number,
  silence: Float32Array,
  seed: number,
  onStep: (step: number, total: number) => void,
): Promise<Float32Array> => {
  const dit = await loadSession(cache, 'dit/dit_step_int8pc.onnx');
  const context = new Float32Array(frames * 128);
  for (let i = 0; i < frames; i++) {
    context.set(silence.subarray(i * LATENT_DIM, (i + 1) * LATENT_DIM), i * 128);
    context.fill(1, i * 128 + LATENT_DIM, i * 128 + 128);
  }
  const normal = seededNormal(seed);
  const x = new Float32Array(frames * LATENT_DIM);
  for (let i = 0; i < x.length; i++) x[i] = normal();
  const ones = new Float32Array(frames).fill(1);
  for (let i = 0; i < STEPS.length; i++) {
    const t = STEPS[i] ?? 0;
    const feeds = pick(dit, {
      hidden_states: new ort.Tensor('float32', x, [1, frames, LATENT_DIM]),
      timestep: new ort.Tensor('float32', new Float32Array([t]), [1]),
      encoder_hidden_states: cond.encH,
      context_latents: new ort.Tensor('float32', context, [1, frames, 128]),
      encoder_attention_mask: cond.encM,
      attention_mask: new ort.Tensor('float32', ones, [1, frames]),
    });
    const result = await dit.run(feeds);
    const out = (result[dit.outputNames[0] ?? ''] as ort.Tensor).data as Float32Array;
    const next = i === STEPS.length - 1 ? 0 : (STEPS[i + 1] ?? 0);
    const dt = t - next;
    for (let j = 0; j < x.length; j++) x[j] = (x[j] ?? 0) - (out[j] ?? 0) * dt;
    onStep(i + 1, STEPS.length);
    await yieldToPaint();
  }
  await dit.release();
  return x;
};

const decodeLatents = async (cache: Cache, x: Float32Array, frames: number): Promise<Float32Array[]> => {
  const vae = await loadSession(cache, 'vae/vae_decoder.onnx');
  // Channel-first layout for the decoder, then windows of WINDOW frames joined in order.
  const latents = new Float32Array(LATENT_DIM * frames);
  for (let i = 0; i < frames; i++) for (let c = 0; c < LATENT_DIM; c++) latents[c * frames + i] = x[i * LATENT_DIM + c] ?? 0;
  const left: Float32Array[] = [];
  const right: Float32Array[] = [];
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
  await vae.release();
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

// Makes a clip from a style text and lyrics. Returns the WAV and the clip length in seconds.
export const generateAceMusic = async (
  caption: string,
  lyrics: string,
  requestedSeconds: number,
  onStage: AceStage,
  onStep: (step: number, total: number) => void,
  seed: number = Math.floor(Math.random() * 2 ** 31),
): Promise<{ blob: Blob; seconds: number }> => {
  if (!(await aceModelStored())) throw new Error('The music model is not downloaded yet');
  const cache = await openCache();
  configureOrt();

  onStage('Music: reading the style and lyrics');
  const tokenizer = new PreTrainedTokenizer(
    JSON.parse(await (await readBlob(cache, 'tokenizer/tokenizer.json')).text()),
    JSON.parse(await (await readBlob(cache, 'tokenizer/tokenizer_config.json')).text()),
  );
  const { seconds, textIds, lyricIds } = plan(tokenizer, caption, lyrics, requestedSeconds);
  const frames = seconds * FRAMES_PER_SECOND;

  onStage('Music: reading the words');
  const silence = new Float32Array(await (await readBlob(cache, 'browser/silence_head_3000_fp32.bin')).arrayBuffer());
  const lyricEmb = await lyricEmbeddings(cache, lyricIds);

  onStage('Music: understanding the style (text encoder)');
  const qwen = await loadSession(cache, 'encoders/qwen3_embedding_int8.onnx');
  const qOut = await qwen.run(
    pick(qwen, {
      input_ids: new ort.Tensor('int64', BigInt64Array.from(textIds.map(BigInt)), [1, textIds.length]),
      attention_mask: new ort.Tensor('int64', BigInt64Array.from(textIds.map(() => 1n)), [1, textIds.length]),
    }),
  );
  const textH = qOut[qwen.outputNames[0] ?? ''] as ort.Tensor;
  const textHidden = new Float32Array(textH.data as Float32Array);
  await qwen.release();

  onStage('Music: combining the style and the lyrics');
  const cond = await loadSession(cache, 'encoders/condition_encoder_int8.onnx');
  const L1 = textIds.length;
  const L2 = lyricIds.length;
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
  const cond2 = { encH: cOut[cond.outputNames[0] ?? ''] as ort.Tensor, encM: cOut[cond.outputNames[1] ?? ''] as ort.Tensor };
  await cond.release();

  onStage(`Music: making ${seconds} s of sound, step by step`);
  const latents = await sampleLatents(cache, cond2, frames, silence, seed, onStep);

  onStage('Music: decoding the sound');
  const channels = await decodeLatents(cache, latents, frames);

  onStage('Music: writing the WAV file');
  await yieldToPaint();
  return { blob: encodeWav(channels, RATE), seconds };
};

// The VAE decoder, the DiT and the encoders are released after each stage, so there is nothing to unload between clips.
export const unloadAceEngine = async (): Promise<void> => {};
