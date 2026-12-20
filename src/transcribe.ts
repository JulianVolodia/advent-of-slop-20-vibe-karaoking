// Speech to text in the browser: Whisper (tiny, multilingual) through transformers.js. The model is downloaded once
// from the Hugging Face hub and cached by the browser. The song is read from the local file and never uploaded.
import { pipeline } from '@huggingface/transformers';

export type Segment = { text: string; start: number };

type Chunk = { text: string; timestamp: [number, number | null] };
type Recognizer = (audio: Float32Array, options: Record<string, unknown>) => Promise<{ text: string; chunks?: Chunk[] }>;

const MODEL = 'onnx-community/whisper-small';

let recognizer: Promise<Recognizer> | null = null;

const loadRecognizer = (onStatus: (text: string) => void): Promise<Recognizer> => {
  if (recognizer === null) {
    recognizer = pipeline('automatic-speech-recognition', MODEL, {
      dtype: 'q4',
      progress_callback: (info: { status?: string; file?: string; progress?: number }) => {
        if (info.status === 'progress' && typeof info.progress === 'number') {
          onStatus(`Loading the speech model: ${Math.round(info.progress)}%`);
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

// Transcribes the audio at url into lines with start times. Whisper's segments are phrases, so each one is a line.
export const transcribe = async (audio: Float32Array, onStatus: (text: string) => void): Promise<Segment[]> => {
  const asr = await loadRecognizer(onStatus);
  onStatus('Listening to the song. This can take a while for a long song.');
  const result = await asr(audio, {
    return_timestamps: true,
    chunk_length_s: 30,
    stride_length_s: 5,
  });
  const chunks = result.chunks ?? [];
  return chunks
    .map((chunk) => ({ text: chunk.text.trim(), start: chunk.timestamp[0] ?? 0 }))
    .filter((segment) => segment.text !== '');
};
