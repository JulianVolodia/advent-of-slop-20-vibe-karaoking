// Stage 3 of the 5Hz port (docs/5hz-port.md): the codes-phase logits processor and the metadata block.
//
// Mirrors two parts of the official code:
// - constrained_logits_processor.py, CODES_GENERATION state: only audio-code tokens and the end token are allowed,
//   the end token is blocked until the target code count is reached, and then it is forced.
// - llm_inference.py: _format_metadata_as_cot (writes the YAML block that the codes prompt carries) and
//   parse_lm_output (reads the fields back).
//
// Not ported here: the metadata FSM (Phase 1). The official path skips Phase 1 when bpm, keyscale, timesignature and
// duration are all given (has_all_metas), and the block is then formatted from those values.
//
// Erasable TypeScript only (no enums, no parameter properties) so Node can run this file directly.

import { LM5HZ, type TokenConstraint } from './lm5hz.ts';

// DURATION_MIN / DURATION_MAX from acestep/constants.py.
export const DURATION_MIN = 10;
export const DURATION_MAX = 600;

// 5 codes per second (the 5 Hz LM rate); llm_inference.py::_compute_max_new_tokens and set_target_duration.
export function targetCodesFor(seconds: number): number {
  const clamped = Math.max(DURATION_MIN, Math.min(DURATION_MAX, seconds));
  return Math.trunc(clamped * 5);
}

// Codes-phase constraint. count is the number of audio codes emitted so far.
export function codesConstraint(targetCodes: number, eosId: number = LM5HZ.eosId): TokenConstraint & { readonly count: number } {
  const lo = LM5HZ.audioCode0Id;
  const hi = LM5HZ.audioCode0Id + LM5HZ.maxCode;
  let count = 0;
  return {
    get count() {
      return count;
    },
    apply(logits: Float32Array): void {
      if (count >= targetCodes) {
        // Target reached: keep only the end token.
        const eos = logits[eosId]!;
        logits.fill(-Infinity);
        logits[eosId] = eos;
        return;
      }
      // Only codes 0..63999 (contiguous token ids); the end token is blocked until the target is reached.
      for (let i = 0; i < logits.length; i++) {
        if (i < lo || i > hi) logits[i] = -Infinity;
      }
    },
    update(token: number): void {
      if (token >= lo && token <= hi) count++;
    },
  };
}

// ---------------------------------------------------------------------------------------------------------------
// Metadata block (_format_metadata_as_cot)
// ---------------------------------------------------------------------------------------------------------------

export interface CotMetadata {
  bpm?: number | string | null;
  caption?: string | null;
  duration?: number | string | null;
  keyscale?: string | null;
  language?: string | null;
  timesignature?: number | string | null;
}

const COT_KEYS = ['bpm', 'caption', 'duration', 'keyscale', 'language', 'timesignature'] as const; // already sorted

// Strings that PyYAML would read as a non-string scalar (bool, null, number) get quoted.
const YAML_SPECIAL_WORD = /^(y|yes|n|no|true|false|on|off|null|~)$/i;
const YAML_NUMBER_LIKE = /^[-+]?(\d[\d_]*(\.\d*)?|\.\d+)([eE][-+]?\d+)?$/;

function needsQuotes(s: string): boolean {
  if (s === '') return true;
  if (/^\s|\s$/.test(s)) return true;
  if (/[\n\r\t]/.test(s)) return true;
  if (/^[-?:,[\]{}#&*!|>'"%@`]/.test(s)) return true;
  if (/: |\s#|:$/.test(s)) return true;
  return YAML_SPECIAL_WORD.test(s) || YAML_NUMBER_LIKE.test(s);
}

// PyYAML folds a long scalar at a single space once the line is past 80 columns; continuation lines are indented 2.
function foldScalar(prefix: string, token: string): string {
  let out = prefix;
  let col = prefix.length;
  const chars = Array.from(token);
  for (let i = 0; i < chars.length; i++) {
    const ch = chars[i]!;
    const single = ch === ' ' && i > 0 && i + 1 < chars.length && chars[i - 1] !== ' ' && chars[i + 1] !== ' ';
    if (single && col > 80) {
      out += '\n  ';
      col = 2;
      continue;
    }
    out += ch;
    col++;
  }
  return out;
}

function yamlLine(key: string, value: string | number): string {
  if (typeof value === 'number') return `${key}: ${value}`;
  const token = needsQuotes(value) ? `'${value.replace(/'/g, "''")}'` : value;
  return foldScalar(`${key}: `, token);
}

// Same output as yaml.dump({...}, allow_unicode=True, sort_keys=True) for the six fields, wrapped in <think> tags.
export function formatMetadataCot(meta: CotMetadata): string {
  const lines: string[] = [];
  for (const key of COT_KEYS) {
    let value: string | number | null | undefined = meta[key];
    if (value === null || value === undefined) continue;
    if (key === 'timesignature' && typeof value === 'string' && value.endsWith('/4')) value = value.slice(0, -2);
    if (typeof value === 'string' && /^[0-9]+$/.test(value)) value = Number(value);
    lines.push(yamlLine(key, value));
  }
  return `<think>\n${lines.join('\n')}\n</think>`;
}

function unquoteScalar(v: string): string {
  if (v.length >= 2 && v.startsWith("'") && v.endsWith("'")) return v.slice(1, -1).replace(/''/g, "'");
  if (v.length >= 2 && v.startsWith('"') && v.endsWith('"')) {
    try {
      return JSON.parse(v) as string;
    } catch {
      return v;
    }
  }
  return v;
}

// Line-based reader with the same field rules as parse_lm_output (tags skipped, a field starts at column 0 with ':',
// indented lines continue the value). One difference: quoted scalars are unquoted, so parse(format(m)) returns m.
export function parseMetadataCot(output: string): CotMetadata {
  let reasoning = '';
  const tag = /<think>([\s\S]*?)<\/think>/.exec(output);
  if (tag) reasoning = tag[1]!.trim();
  if (!reasoning) reasoning = (output.split('<|audio_code_')[0] ?? '').trim();

  const fields: Record<string, string> = {};
  const state = { key: null as string | null, values: [] as string[] };
  const save = () => {
    if (state.key !== null && state.values.length > 0) fields[state.key] = state.values.join('\n');
    state.key = null;
    state.values = [];
  };
  for (const line of reasoning.split('\n')) {
    if (line.trim().startsWith('<')) continue;
    if (line.length > 0 && !/\s/.test(line[0]!) && line.includes(':')) {
      save();
      const idx = line.indexOf(':');
      state.key = line.slice(0, idx).trim().toLowerCase();
      const first = line.slice(idx + 1);
      if (first.trim()) state.values.push(first);
    } else if (/^[ \t]/.test(line) && state.key !== null) {
      state.values.push(line);
    }
  }
  save();

  const meta: CotMetadata = {};
  for (const k of COT_KEYS) {
    const raw = fields[k];
    if (raw === undefined) continue;
    if (k === 'caption') {
      const joined = raw
        .split('\n')
        .map((l) => l.trim())
        .filter((l) => l.length > 0)
        .join(' ');
      meta.caption = unquoteScalar(joined);
      continue;
    }
    const v = unquoteScalar(raw.trim());
    if (k === 'bpm' || k === 'duration') {
      meta[k] = /^-?\d+$/.test(v) ? Number(v) : v;
    } else {
      meta[k] = v;
    }
  }
  return meta;
}
