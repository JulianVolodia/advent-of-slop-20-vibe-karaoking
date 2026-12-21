// Tests for the pure parts of the ACE-Step engine. Run with `pnpm test`; no models or browser are needed.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { chooseSeconds, DEFAULT_SECONDS, FRAMES_PER_SECOND, halfToFloat, lyricSeconds, lyricText, MAX_SECONDS, MIN_SECONDS, metas, promptText } from './ace-plan.ts';

test('the clip length limits: 10 to 120 s, default 30 s', () => {
  assert.equal(FRAMES_PER_SECOND, 25);
  assert.equal(MIN_SECONDS, 10);
  assert.equal(MAX_SECONDS, 120);
  assert.equal(DEFAULT_SECONDS, 30);
});

test('the length follows the number of sung lines', () => {
  assert.equal(lyricSeconds(''), MIN_SECONDS);
  assert.equal(lyricSeconds('[Verse 1]\n\none\ntwo\n'), 12);
  const twelve = Array.from({ length: 12 }, (_, i) => `line ${i}`).join('\n');
  assert.equal(lyricSeconds(`[Verse 1]\n${twelve}\n[Chorus]`), 46);
  const many = Array.from({ length: 200 }, (_, i) => `line ${i}`).join('\n');
  assert.equal(lyricSeconds(many), MAX_SECONDS);
});

test('the requested length is used when the text fits', () => {
  assert.equal(chooseSeconds(() => 50, 20), 30);
  assert.equal(chooseSeconds(() => 50, 20, 45), 46);
  assert.equal(chooseSeconds(() => 50, 20, 61), 62);
  assert.equal(chooseSeconds(() => 50, 20, 500), 120);
  assert.equal(chooseSeconds(() => 50, 20, 3), MIN_SECONDS);
});

test('the approved template text needs 26 s, not 24 s', () => {
  // Measured in the browser: 104 style tokens and 198 lyric tokens make a condition sequence of 303.
  // The DiT accepts at most frames / 2 of them: 300 for 24 s (fails at 301), 325 for 26 s.
  const seconds = chooseSeconds(() => 104, 198, 24);
  assert.equal(seconds, 26);
});

test('a short request gives the minimum length', () => {
  assert.equal(chooseSeconds(() => 50, 20, 3), MIN_SECONDS);
});

test('the chosen length is always even', () => {
  for (const lyricTokens of [1, 37, 120, 198, 260]) {
    const seconds = chooseSeconds((s) => 60 + s, lyricTokens);
    assert.equal(seconds % 2, 0, `odd length ${seconds} for ${lyricTokens} lyric tokens`);
  }
});

test('the chosen length always fits the DiT limit', () => {
  for (const lyricTokens of [1, 37, 120, 198, 260, 340]) {
    const style = (s: number): number => 104 + (s % 2);
    let seconds: number;
    try {
      seconds = chooseSeconds(style, lyricTokens);
    } catch {
      continue;
    }
    assert.ok(style(seconds) + lyricTokens + 1 <= (seconds * FRAMES_PER_SECOND) / 2);
  }
});

test('lyrics that cannot fit in 120 s are refused with a message', () => {
  assert.throws(() => chooseSeconds(() => 300, 1600), /too long for 120 s/);
});

test('the style text states the length and the approved setup', () => {
  const text = promptText('Rock ballad', 26);
  assert.equal(
    text,
    '# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\nRock ballad\n\n# Metas\n' +
      '- bpm: N/A\n- timesignature: 4/4\n- keyscale: E minor\n- duration: 26 seconds\n<|endoftext|>\n',
  );
  assert.equal(metas(26), '- bpm: N/A\n- timesignature: 4/4\n- keyscale: E minor\n- duration: 26 seconds\n');
});

test('the lyric text has the language and lyric headers', () => {
  assert.equal(lyricText('[Verse 1]\nHello'), '# Languages\nen\n\n# Lyric\n[Verse 1]\nHello<|endoftext|>');
});

test('half-precision values decode exactly', () => {
  assert.equal(halfToFloat(0x0000), 0);
  assert.equal(halfToFloat(0x3c00), 1);
  assert.equal(halfToFloat(0xc000), -2);
  assert.equal(halfToFloat(0x0001), 2 ** -24);
  assert.equal(halfToFloat(0x3555), 0.333251953125);
  assert.equal(halfToFloat(0x7c00), Infinity);
  assert.equal(halfToFloat(0xfc00), -Infinity);
  assert.ok(Number.isNaN(halfToFloat(0x7e00)));
});
