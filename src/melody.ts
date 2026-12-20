// A melody for the lyrics, made without any model: one note per syllable, on a pentatonic scale, over a simple chord
// pad. It is rendered to a WAV in the browser with the Web Audio API, so it can be loaded into the player like a song.

const SCALE = [60, 62, 64, 67, 69, 72, 74, 76]; // C major pentatonic, MIDI numbers
const CHORDS = [
  [48, 52, 55], // C
  [45, 48, 52], // Am
  [41, 45, 48], // F
  [43, 47, 50], // G
];
const BEAT = 0.5; // seconds: 120 beats per minute

export type Note = { start: number; duration: number; midi: number };
export type Melody = { notes: Note[]; starts: number[]; total: number };

const midiToHz = (midi: number): number => 440 * 2 ** ((midi - 69) / 12);

// Syllables are counted as groups of vowels, which is close enough for a melody.
export const syllables = (line: string): number => Math.max(1, (line.toLowerCase().match(/[aeiouy]+/g) ?? []).length);

// rawLines: the lyrics line by line, as typed. Blank lines become a rest, and get no start time.
export const buildMelody = (rawLines: string[]): Melody => {
  let seed = 7;
  const random = (): number => {
    seed = (seed * 16807) % 2147483647;
    return seed / 2147483647;
  };
  let degree = 2;
  let t = BEAT;
  const notes: Note[] = [];
  const starts: number[] = [];
  for (const raw of rawLines) {
    const line = raw.trim();
    if (line === '') {
      t += 2 * BEAT;
      continue;
    }
    starts.push(t);
    const count = syllables(line);
    for (let i = 0; i < count; i++) {
      const last = i === count - 1;
      if (last) {
        // A line ends on a settled note: the tonic or the fifth.
        degree = random() < 0.5 ? 0 : 3;
      } else {
        const step = random() < 0.7 ? (random() < 0.5 ? -1 : 1) : random() < 0.5 ? -2 : 2;
        degree = Math.min(SCALE.length - 1, Math.max(0, degree + step));
      }
      const duration = (last ? 2 : 1) * BEAT;
      notes.push({ start: t, duration, midi: SCALE[degree] ?? 60 });
      t += duration;
    }
    t += BEAT;
  }
  return { notes, starts, total: t };
};

// Renders the melody and the chord pad to a 16-bit stereo WAV.
export const renderMelody = async (melody: Melody): Promise<Blob> => {
  const sampleRate = 44100;
  const length = Math.ceil((melody.total + 2) * sampleRate);
  const context = new OfflineAudioContext(2, length, sampleRate);

  for (const note of melody.notes) {
    const osc = context.createOscillator();
    osc.type = 'triangle';
    osc.frequency.value = midiToHz(note.midi);
    const gain = context.createGain();
    gain.gain.setValueAtTime(0, note.start);
    gain.gain.linearRampToValueAtTime(0.35, note.start + 0.02);
    gain.gain.setValueAtTime(0.35, note.start + note.duration - 0.08);
    gain.gain.linearRampToValueAtTime(0, note.start + note.duration);
    osc.connect(gain).connect(context.destination);
    osc.start(note.start);
    osc.stop(note.start + note.duration);
  }

  const barLength = 4 * BEAT;
  const bars = Math.ceil(melody.total / barLength);
  for (let bar = 0; bar < bars; bar++) {
    const chord = CHORDS[bar % CHORDS.length] ?? [48, 52, 55];
    const start = bar * barLength;
    for (const midi of chord) {
      const osc = context.createOscillator();
      osc.type = 'sine';
      osc.frequency.value = midiToHz(midi);
      const gain = context.createGain();
      gain.gain.setValueAtTime(0, start);
      gain.gain.linearRampToValueAtTime(0.08, start + 0.2);
      gain.gain.setValueAtTime(0.08, start + barLength - 0.2);
      gain.gain.linearRampToValueAtTime(0, start + barLength);
      osc.connect(gain).connect(context.destination);
      osc.start(start);
      osc.stop(start + barLength);
    }
  }

  return encodeWav(await context.startRendering());
};

// 16-bit PCM WAV from an AudioBuffer.
const encodeWav = (buffer: AudioBuffer): Blob => {
  const channels = buffer.numberOfChannels;
  const frames = buffer.length;
  const rate = buffer.sampleRate;
  const dataSize = frames * channels * 2;
  const view = new DataView(new ArrayBuffer(44 + dataSize));
  const text = (offset: number, value: string): void => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  text(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  text(8, 'WAVE');
  text(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * channels * 2, true);
  view.setUint16(32, channels * 2, true);
  view.setUint16(34, 16, true);
  text(36, 'data');
  view.setUint32(40, dataSize, true);

  const sources = Array.from({ length: channels }, (_, c) => buffer.getChannelData(c));
  let offset = 44;
  for (let i = 0; i < frames; i++) {
    for (const samples of sources) {
      const s = Math.max(-1, Math.min(1, samples[i] ?? 0));
      view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      offset += 2;
    }
  }
  return new Blob([view.buffer], { type: 'audio/wav' });
};
