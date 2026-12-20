// Speech to text in the browser: Whisper (medium, multilingual) through transformers.js. The model is downloaded once
// from the Hugging Face hub and cached by the browser. The song is read from the local file and never uploaded.
import { pipeline } from '@huggingface/transformers';

export type Segment = { text: string; start: number };

type Chunk = { text: string; timestamp: [number, number | null] };
type Recognizer = (audio: Float32Array, options: Record<string, unknown>) => Promise<{ text: string; chunks?: Chunk[] }>;

const MODEL = 'onnx-community/whisper-medium-ONNX';

let recognizer: Promise<Recognizer> | null = null;

// onProgress gets the percentage of the file being downloaded, and that file's name.
const loadRecognizer = (onProgress: (percent: number, file: string) => void): Promise<Recognizer> => {
  if (recognizer === null) {
    recognizer = pipeline('automatic-speech-recognition', MODEL, {
      dtype: 'q4',
      progress_callback: (info: { status?: string; file?: string; progress?: number }) => {
        if (info.status === 'progress' && typeof info.progress === 'number') {
          onProgress(info.progress, info.file ?? '');
        }
      },
    }) as unknown as Promise<Recognizer>;
    // A failed load must not stay cached, or every later try would fail the same way.
    recognizer.catch(() => {
      recognizer = null;
    });
  }
  return recognizer;
};

// Downloads the speech model now, without transcribing anything, so the first transcription does not wait for it.
export const loadSpeechModel = async (onProgress: (percent: number, file: string) => void): Promise<void> => {
  await loadRecognizer(onProgress);
};

// Frees the speech model from memory, so that the language model can be loaded in its place.
export const unloadSpeechModel = async (): Promise<void> => {
  const current = recognizer;
  recognizer = null;
  if (current === null) return;
  const loaded = await current.catch(() => null);
  if (loaded !== null) await (loaded as unknown as { dispose?: () => Promise<void> }).dispose?.();
};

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
  // The song is worked through in 30-second windows, so the status can show the lines as they are recognised.
  const rate = 16000;
  const window = 30 * rate;
  const windows = Math.max(1, Math.ceil(audio.length / window));
  const collected: Segment[] = [];
  onStatus('Listening to the song. Starting...');
  for (let i = 0; i < windows; i++) {
    const offset = i * window;
    const slice = audio.subarray(offset, Math.min(audio.length, offset + window));
    const result = await asr(slice, { return_timestamps: true });
    for (const chunk of result.chunks ?? []) {
      const text = chunk.text.trim();
      if (text === '' || isNoise(text)) continue;
      collected.push({ text, start: offset / rate + (chunk.timestamp[0] ?? 0) });
    }
    const latest = collected.slice(-3).map((segment) => segment.text).join(' / ');
    const percent = Math.round(((i + 1) / windows) * 100);
    onStatus(`Listening: ${percent}% of the song. Latest: ${latest || '(no words yet)'}`);
  }
  const segments = collected;
  // Whisper repeats a phrase when it runs out of real words; keep only the first of a run of identical lines.
  return segments.filter((segment, i) => i === 0 || segment.text !== segments[i - 1]?.text);
};
