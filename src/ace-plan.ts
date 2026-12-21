// Pure parts of the ACE-Step engine: the prompt text, the clip length and the half-float decoding. No imports, so they
// can be tested in Node without the models (see ace-plan.test.ts).

export const FRAMES_PER_SECOND = 25; // one latent frame every 1920 samples at 48 kHz
export const MIN_SECONDS = 10;
// The stored silence head has 1000 frames, which caps the clip at 40 s. Even, because the DiT works on pairs of frames.
export const MAX_SECONDS = Math.floor(1000 / FRAMES_PER_SECOND / 2) * 2;

const DIT_INSTRUCTION = 'Fill the audio semantic mask based on the given conditions:';
const LANGUAGE = 'en';

// The approved setup: no BPM, key E minor.
export const metas = (seconds: number): string =>
  `- bpm: N/A\n- timesignature: 4/4\n- keyscale: E minor\n- duration: ${seconds} seconds\n`;

export const promptText = (caption: string, seconds: number): string =>
  `# Instruction\n${DIT_INSTRUCTION}\n\n# Caption\n${caption}\n\n# Metas\n${metas(seconds)}<|endoftext|>\n`;

export const lyricText = (lyrics: string): string => `# Languages\n${LANGUAGE}\n\n# Lyric\n${lyrics}<|endoftext|>`;

// Picks the clip length. The condition sequence (style tokens + lyric tokens + 1) has to fit in half the latent frames,
// the DiT's limit. The length is even. The style text states the length, so its token count is asked for each length.
export const chooseSeconds = (styleTokens: (seconds: number) => number, lyricTokens: number): number => {
  for (let seconds = MIN_SECONDS; seconds <= MAX_SECONDS; seconds += 2) {
    const needed = styleTokens(seconds) + lyricTokens + 1;
    if (needed <= (seconds * FRAMES_PER_SECOND) / 2) return seconds;
  }
  throw new Error(`The style and lyrics are too long for ${MAX_SECONDS} s. Shorten the lyrics.`);
};

// IEEE 754 half precision to a JavaScript number.
export const halfToFloat = (h: number): number => {
  const sign = h & 0x8000 ? -1 : 1;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;
  if (exp === 0) return sign * frac * 2 ** -24;
  if (exp === 31) return frac ? NaN : sign * Infinity;
  return sign * (1 + frac / 1024) * 2 ** (exp - 15);
};
