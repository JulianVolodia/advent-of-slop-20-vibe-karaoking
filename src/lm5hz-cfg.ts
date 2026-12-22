// Codes generation with classifier-free guidance for the ACE-Step 5Hz LM, as _generate_with_cfg_custom does:
// logits = uncond + scale * (cond - uncond). Two streams run side by side, each with its own KV cache: the conditional
// prompt (caption, lyrics and the metadata block) and the unconditional prompt (the negative prompt and an empty
// reasoning block). The constraint (lm5hz-constrained.ts) is applied to the guided logits, then one token is sampled
// and fed to both streams.
//
// The prompt is run in one call (batched prefill). The 8-bit graph gives the same logits as feeding it token by token
// (checked with workflow-checks/lm_prefill_check.py), so the faster path is used.

import type * as Ort from 'onnxruntime-web';
import { LM5HZ, sampleToken, top2Margin, type GenerateResult, type Lm5hzSession, type OrtTensorModule, type SamplingOptions, type TokenConstraint } from './lm5hz';

export interface GuidedOptions extends SamplingOptions {
  scale: number; // classifier-free guidance; 1 or less means no guidance (only the conditional stream runs)
  maxNew: number;
  rand: () => number; // uniform in [0, 1); one draw per sampled token
  eosId?: number;
  constraint?: TokenConstraint;
  onToken?: (token: number, step: number) => void;
}

type Past = Record<string, Ort.Tensor>;
type Stream = { logits: Float32Array; past: Past };

const emptyPast = (ort: OrtTensorModule): Past => {
  const past: Past = {};
  for (let l = 0; l < LM5HZ.layers; l++) {
    past[`past_k_${l}`] = new ort.Tensor('float32', new Float32Array(0), [1, LM5HZ.kvHeads, 0, LM5HZ.headDim]);
    past[`past_v_${l}`] = new ort.Tensor('float32', new Float32Array(0), [1, LM5HZ.kvHeads, 0, LM5HZ.headDim]);
  }
  return past;
};

// One call with new token ids on top of a cache. Returns the last position's logits (a copy) and the new cache.
const step = async (ort: OrtTensorModule, session: Lm5hzSession, past: Past, ids: readonly number[]): Promise<Stream> => {
  const feeds: Record<string, Ort.Tensor> = {
    ...past,
    input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, (t) => BigInt(t)), [1, ids.length]),
  };
  const out = await session.run(feeds);
  const logits = new Float32Array(out['logits']!.data as Float32Array);
  const next: Past = {};
  for (let l = 0; l < LM5HZ.layers; l++) {
    next[`past_k_${l}`] = out[`present_k_${l}`]!;
    next[`past_v_${l}`] = out[`present_v_${l}`]!;
  }
  return { logits, past: next };
};

// The guided logits: uncond + scale * (cond - uncond), in a new array.
const guide = (cond: Float32Array, uncond: Float32Array, scale: number): Float32Array => {
  const out = new Float32Array(cond.length);
  for (let j = 0; j < cond.length; j++) {
    const u = uncond[j] ?? 0;
    out[j] = u + scale * ((cond[j] ?? 0) - u);
  }
  return out;
};

export async function generateCodesGuided(
  ort: OrtTensorModule,
  session: Lm5hzSession,
  condIds: readonly number[],
  uncondIds: readonly number[],
  opts: GuidedOptions,
): Promise<GenerateResult> {
  const guided = opts.scale > 1;
  const eos = opts.eosId ?? LM5HZ.eosId;
  let cond = await step(ort, session, emptyPast(ort), condIds);
  let uncond: Stream | null = guided ? await step(ort, session, emptyPast(ort), uncondIds) : null;

  const tokens: number[] = [];
  const margins: number[] = [];
  for (let i = 0; i < opts.maxNew; i++) {
    margins.push(top2Margin(cond.logits));
    const logits = uncond ? guide(cond.logits, uncond.logits, opts.scale) : cond.logits.slice();
    opts.constraint?.apply(logits);
    const token = sampleToken(logits, opts, opts.rand);
    opts.constraint?.update(token);
    tokens.push(token);
    opts.onToken?.(token, i);
    if (token === eos) break;
    cond = await step(ort, session, cond.past, [token]);
    if (uncond) uncond = await step(ort, session, uncond.past, [token]);
  }
  return { tokens, margins };
}
