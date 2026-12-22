// Stage 2 of the 5Hz port (docs/5hz-port.md): the codes generation loop for the ACE-Step 5Hz LM.
//
// The decoder step is the int8 ONNX export (lm5hz_step_int8.onnx): inputs input_ids [1, n] (int64) and
// past_k_<l> / past_v_<l> [1, 8, past, 128]; outputs logits [1, 217204] (last position) and present_k_<l> / present_v_<l>.
// Positions come from the past length, so there is no attention mask.
//
// The KV cache is the present_* outputs fed straight back as the next past_* inputs (no copies), so a later WebGPU
// backend can keep them on the GPU.
//
// Erasable TypeScript only (type-only imports, no enums, no parameter properties) so Node can run this file directly.

import type * as Ort from 'onnxruntime-web';

export const LM5HZ = {
  layers: 28,
  kvHeads: 8,
  headDim: 128,
  vocab: 217204,
  eosId: 151645, // <|im_end|>
  audioCode0Id: 151669, // <|audio_code_0|>; code k is token audioCode0Id + k
  maxCode: 63999,
} as const;

// Only the constructor is needed from onnxruntime-web, so both the wasm and the webgpu builds fit.
export type OrtTensorModule = { Tensor: typeof Ort.Tensor };
export type Lm5hzSession = Ort.InferenceSession;

export interface SamplingOptions {
  temperature: number; // 0 means greedy (argmax)
  topK: number; // 0 disables top-k
  topP: number; // values <= 0 or >= 1 disable top-p
}

// Logits processor (lm5hz-constrained.ts): apply runs on a copy of each step's logits before sampling, update sees
// every sampled token.
export interface TokenConstraint {
  apply(logits: Float32Array): void;
  update(token: number): void;
}

export interface GenerateOptions extends SamplingOptions {
  maxNew: number;
  rand: () => number; // uniform in [0, 1); one draw per sampled token, none when greedy
  eosId?: number;
  constraint?: TokenConstraint;
  onToken?: (token: number, step: number) => void;
}

export interface GenerateResult {
  tokens: number[]; // every generated token, including the end token when it was hit
  margins: number[]; // top-1 minus top-2 raw logit per step (diagnostic: small margins mean fragile choices)
}

// Shared PRNG used by the Python reference too (ref_lm5hz.py, Mulberry32). torch.multinomial cannot be reproduced
// in JS, so "seed" means this generator on both sides.
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Min-heap over the k largest values; the heap root is the k-th largest.
function kthLargest(x: Float32Array, k: number): number {
  const heap = new Float32Array(k);
  let n = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i]!;
    if (n < k) {
      let c = n++;
      heap[c] = v;
      while (c > 0) {
        const p = (c - 1) >> 1;
        if (heap[p]! <= heap[c]!) break;
        const tmp = heap[p]!;
        heap[p] = heap[c]!;
        heap[c] = tmp;
        c = p;
      }
    } else if (v > heap[0]!) {
      heap[0] = v;
      let c = 0;
      for (;;) {
        const l = 2 * c + 1;
        const r = l + 1;
        let m = c;
        if (l < n && heap[l]! < heap[m]!) m = l;
        if (r < n && heap[r]! < heap[m]!) m = r;
        if (m === c) break;
        const tmp = heap[m]!;
        heap[m] = heap[c]!;
        heap[c] = tmp;
        c = m;
      }
    }
  }
  return heap[0]!;
}

// Same filter order as llm_inference.py::_generate_with_constrained_decoding: top-k, then top-p (on the raw logits),
// then temperature, softmax and one inverse-CDF draw over the vocabulary in index order.
export function sampleToken(logits: Float32Array, o: SamplingOptions, rand: () => number): number {
  const V = logits.length;

  // Top-k: remove values strictly below the k-th largest (ties are kept, as in the Python code).
  let kth = -Infinity;
  if (o.topK > 0 && o.topK < V) kth = kthLargest(logits, o.topK);
  let cand: number[] = [];
  for (let i = 0; i < V; i++) {
    const x = logits[i]!;
    if (x !== -Infinity && x >= kth) cand.push(i);
  }

  if (o.temperature <= 0) {
    // Greedy: argmax over the filtered set, first index wins ties (cand is in index order).
    let best = cand[0]!;
    for (const i of cand) if (logits[i]! > logits[best]!) best = i;
    return best;
  }

  // Top-p: sort the survivors by (value desc, index asc), keep the smallest prefix whose mass exceeds top_p
  // (the Python code keeps the first token that crosses the threshold).
  if (o.topP > 0 && o.topP < 1) {
    const sorted = cand.slice().sort((a, b) => logits[b]! - logits[a]! || a - b);
    const m = logits[sorted[0]!]!;
    const probs = sorted.map((i) => Math.exp(logits[i]! - m));
    let total = 0;
    for (const p of probs) total += p;
    // Element j (sorted order) is removed when the exclusive prefix mass before it is above top_p; element 0 is kept.
    const kept: number[] = [];
    let before = 0;
    for (let j = 0; j < sorted.length; j++) {
      if (j === 0 || before <= o.topP) kept.push(sorted[j]!);
      before += probs[j]! / total;
    }
    cand = kept.sort((a, b) => a - b);
  }

  // Temperature, softmax, inverse CDF over index-ordered survivors.
  const z = cand.map((i) => logits[i]! / o.temperature);
  let zmax = -Infinity;
  for (const v of z) if (v > zmax) zmax = v;
  const e = z.map((v) => Math.exp(v - zmax));
  let total = 0;
  for (const v of e) total += v;
  const r = rand();
  let c = 0;
  for (let j = 0; j < cand.length; j++) {
    c += e[j]!;
    if (c / total > r) return cand[j]!;
  }
  return cand[cand.length - 1]!;
}

export function top2Margin(logits: Float32Array): number {
  let a = -Infinity;
  let b = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const x = logits[i]!;
    if (x > a) {
      b = a;
      a = x;
    } else if (x > b) {
      b = x;
    }
  }
  return a - b;
}

// Maps a generated token to its audio code, or null for text and control tokens.
export function tokenToCode(token: number): number | null {
  if (token < LM5HZ.audioCode0Id) return null;
  const code = token - LM5HZ.audioCode0Id;
  return code <= LM5HZ.maxCode ? code : null;
}

// Runs the codes loop. promptIds is the chat-formatted prompt (codes phase, after the <think> block), already tokenized.
export async function generateTokens(
  ort: OrtTensorModule,
  session: Lm5hzSession,
  promptIds: readonly number[],
  opts: GenerateOptions,
): Promise<GenerateResult> {
  const { Tensor } = ort;
  const eos = opts.eosId ?? LM5HZ.eosId;

  // Empty cache for the prefill step.
  let past: Record<string, Ort.Tensor> = {};
  for (let l = 0; l < LM5HZ.layers; l++) {
    past[`past_k_${l}`] = new Tensor('float32', new Float32Array(0), [1, LM5HZ.kvHeads, 0, LM5HZ.headDim]);
    past[`past_v_${l}`] = new Tensor('float32', new Float32Array(0), [1, LM5HZ.kvHeads, 0, LM5HZ.headDim]);
  }

  const tokens: number[] = [];
  const margins: number[] = [];
  let input: readonly number[] = promptIds;

  for (let step = 0; step < opts.maxNew; step++) {
    const feeds: Record<string, Ort.Tensor> = {
      ...past,
      input_ids: new Tensor('int64', BigInt64Array.from(input, (t) => BigInt(t)), [1, input.length]),
    };
    const out = await session.run(feeds);
    const raw = out['logits']!.data as Float32Array;
    const logits = opts.constraint ? raw.slice() : raw;

    const nextPast: Record<string, Ort.Tensor> = {};
    for (let l = 0; l < LM5HZ.layers; l++) {
      nextPast[`past_k_${l}`] = out[`present_k_${l}`]!;
      nextPast[`past_v_${l}`] = out[`present_v_${l}`]!;
    }
    past = nextPast;

    margins.push(top2Margin(raw));
    if (opts.constraint) opts.constraint.apply(logits);
    const token = sampleToken(logits, opts, opts.rand);
    opts.constraint?.update(token);
    tokens.push(token);
    opts.onToken?.(token, step);
    if (token === eos) break;
    input = [token];
  }

  return { tokens, margins };
}
