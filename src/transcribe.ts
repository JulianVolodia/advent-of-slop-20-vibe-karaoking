// Speech to text in the browser: Whisper (medium, multilingual) through transformers.js. The model is downloaded once
// from the Hugging Face hub and cached by the browser. The song is read from the local file and never uploaded.
import { pipeline } from '@huggingface/transformers';
import { createModelLoader } from './model-loader';

export type Segment = { text: string; start: number };

type Chunk = { text: string; timestamp: [number, number | null] };
type Recognizer = (audio: Float32Array, options: Record<string, unknown>) => Promise<{ text: string; chunks?: Chunk[] }>;

const MODEL = 'onnx-community/whisper-medium-ONNX';

// The speech model has its own loader: it is loaded once, freed on its own, and never shares state with the others.
// WebGPU is tried first (much faster on a machine with a GPU); if the browser has no WebGPU or it fails, the CPU (WASM) runs it.
const hasWebGPU = (): boolean => typeof navigator !== 'undefined' && 'gpu' in navigator;
const speechLoader = createModelLoader<Recognizer>(
  'speech',
  async (onProgress) => {
    const options = {
      dtype: 'q4' as const,
      progress_callback: (info: { status?: string; file?: string; progress?: number }) => {
        if (info.status === 'progress' && typeof info.progress === 'number') {
          onProgress(info.progress, info.file ?? '');
        }
      },
    };
    if (hasWebGPU()) {
      try {
        return (await pipeline('automatic-speech-recognition', MODEL, { ...options, device: 'webgpu' as const })) as unknown as Recognizer;
      } catch {
        // No usable GPU adapter: fall back to the CPU below.
      }
    }
    return (await pipeline('automatic-speech-recognition', MODEL, options)) as unknown as Recognizer;
  },
  (recognizer) => (recognizer as unknown as { dispose?: () => Promise<void> }).dispose?.(),
);

// onProgress gets the percentage of the file being downloaded, and that file's name.
const loadRecognizer = (onProgress: (percent: number, file: string) => void): Promise<Recognizer> =>
  speechLoader.load(onProgress);

// Downloads the speech model now, without transcribing anything, so the first transcription does not wait for it.
export const loadSpeechModel = async (onProgress: (percent: number, file: string) => void): Promise<void> => {
  await loadRecognizer(onProgress);
};

// Frees the speech model from memory, so that the language model can be loaded in its place.
export const unloadSpeechModel = (): Promise<void> => speechLoader.unload();

// Whisper labels instrumental parts with words like "music" or "♪" instead of lyrics. Those are not lines to sing.
const NOISE_WORD = /^(music|muzyka|instrumental|applause|silence|oklaski|cisza)$/i;
// True when the segment is nothing but such labels, however many times they repeat, with symbols around them.
const isNoise = (text: string): boolean =>
  text
    .replace(/[♪♫*[\](){}.,!?-]/g, ' ')
    .split(/\s+/)
    .filter((word) => word !== '')
    .every((word) => NOISE_WORD.test(word));

// Transcribes the audio at url into lines with start times. Whisper's segments are phrases, so each one is a line.
export const transcribe = async (
  audio: Float32Array,
  onStatus: (text: string) => void,
  onProgress: (percent: number, file: string) => void,
): Promise<Segment[]> => {
  const asr = await loadRecognizer(onProgress);
  // The song is worked through in 30-second windows (Whisper always encodes 30 s, so shorter parts cost as much):
  // the status updates after each one, and once a second while one runs.
  const rate = 16000;
  const window = 30 * rate;
  const windows = Math.max(1, Math.ceil(audio.length / window));
  const total = audio.length / rate;
  const collected: Segment[] = [];
  const clock = (seconds: number): string => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
  const latestLines = (): string => collected.slice(-3).map((segment) => segment.text).join(' / ') || '(no words yet)';
  onStatus('Listening to the song. Starting...');
  for (let i = 0; i < windows; i++) {
    const offset = i * window;
    const slice = audio.subarray(offset, Math.min(audio.length, offset + window));
    const doneSeconds = Math.min(audio.length, offset + window) / rate;
    const percent = Math.round((doneSeconds / total) * 100);
    const partStart = performance.now();
    // While a window is being recognised, the status ticks every second so the page never looks frozen.
    const tick = setInterval(() => {
      const waited = Math.round((performance.now() - partStart) / 1000);
      onStatus(`Listening: ${percent}% (${clock(doneSeconds)} of ${clock(total)}), ${waited} s on this part. Latest: ${latestLines()}`);
    }, 1000);
    let result: { text: string; chunks?: Chunk[] };
    try {
      result = await asr(slice, { return_timestamps: true });
    } finally {
      clearInterval(tick);
    }
    for (const chunk of result.chunks ?? []) {
      const text = chunk.text.trim();
      if (text === '' || isNoise(text)) continue;
      collected.push({ text, start: offset / rate + (chunk.timestamp[0] ?? 0) });
    }
    onStatus(`Listening: ${percent}% (${clock(doneSeconds)} of ${clock(total)}). Latest: ${latestLines()}`);
  }
  const segments = collected;
  // Whisper repeats a phrase when it runs out of real words; keep only the first of a run of identical lines.
  return segments.filter((segment, i) => i === 0 || segment.text !== segments[i - 1]?.text);
};
