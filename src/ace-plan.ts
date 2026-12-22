// Pure parts of the ACE-Step engine: the prompt text, the clip length and the half-float decoding. No imports, so they
// can be tested in Node without the models (see ace-plan.test.ts).

export const FRAMES_PER_SECOND = 25; // one latent frame every 1920 samples at 48 kHz
export const MIN_SECONDS = 10;
export const DEFAULT_SECONDS = 30;
// The stored silence head has 3000 frames, which caps the clip at 120 s. Even, because the DiT works on pairs of frames.
export const MAX_SECONDS = Math.floor(3000 / FRAMES_PER_SECOND / 2) * 2;

const DIT_INSTRUCTION = 'Fill the audio semantic mask based on the given conditions:';
const LANGUAGE = 'en';

// The approved setup: no BPM, key E minor. One source for the DiT text and the 5Hz LM prompt, so both get the same metas.
export const META_BPM: number | null = null;
export const META_KEY = 'E minor';
export const META_TIME_SIGNATURE = '4/4';

export const metas = (seconds: number): string =>
  `- bpm: ${META_BPM ?? 'N/A'}\n- timesignature: ${META_TIME_SIGNATURE}\n- keyscale: ${META_KEY}\n- duration: ${seconds} seconds\n`;

export const promptText = (caption: string, seconds: number): string =>
  `# Instruction\n${DIT_INSTRUCTION}\n\n# Caption\n${caption}\n\n# Metas\n${metas(seconds)}<|endoftext|>\n`;

export const lyricText = (lyrics: string): string => `# Languages\n${LANGUAGE}\n\n# Lyric\n${lyrics}<|endoftext|>`;

// About how long the lyrics take to sing: a sung line is about 3.5 s, plus 4 s before the first line. Section headers
// such as [Verse 1] and blank lines do not count. The result is even and within the limits.
export const SECONDS_PER_LINE = 3.5;
export const lyricSeconds = (lyrics: string): number => {
  const sung = lyrics
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line !== '' && !/^\[.*\]$/.test(line)).length;
  const raw = sung * SECONDS_PER_LINE + 4;
  return Math.min(MAX_SECONDS, Math.max(MIN_SECONDS, Math.ceil(raw / 2) * 2));
};

// Picks the clip length: the requested length, rounded up to an even number and kept within the limits, or longer
// when the text needs it. The condition sequence (style tokens + lyric tokens + 1) has to fit in half the latent frames,
// the DiT's limit. The style text states the length, so its token count is asked for each length.
export const chooseSeconds = (
  styleTokens: (seconds: number) => number,
  lyricTokens: number,
  requested: number = DEFAULT_SECONDS,
): number => {
  const wanted = Math.min(MAX_SECONDS, Math.max(MIN_SECONDS, Math.ceil(requested / 2) * 2));
  for (let seconds = wanted; seconds <= MAX_SECONDS; seconds += 2) {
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
