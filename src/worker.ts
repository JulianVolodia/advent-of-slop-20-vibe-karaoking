// Runs the speech and language models off the main thread, so the page stays responsive while they work.
// The page sends a request, and gets back status lines, streamed text, and the final result.
import { loadSpeechModel, transcribe, type Segment } from './transcribe';
import { finishVerse, loadLanguageModel } from './lyrics';

export type ModelName = 'speech' | 'language';

export type Request =
  | { id: number; kind: 'transcribe'; audio: Float32Array }
  | { id: number; kind: 'verse'; lyrics: string }
  | { id: number; kind: 'load'; model: ModelName };

export type Reply =
  | { id: number; type: 'status'; text: string }
  | { id: number; type: 'progress'; percent: number; file: string }
  | { id: number; type: 'partial'; text: string }
  | { id: number; type: 'segments'; segments: Segment[] }
  | { id: number; type: 'lines'; lines: string[] }
  | { id: number; type: 'loaded' }
  | { id: number; type: 'error'; message: string };

const post = (reply: Reply): void => {
  self.postMessage(reply);
};

self.onmessage = (event: MessageEvent<Request>): void => {
  const request = event.data;
  const onStatus = (text: string): void => post({ id: request.id, type: 'status', text });
  const onProgress = (percent: number, file: string): void =>
    post({ id: request.id, type: 'progress', percent, file });

  if (request.kind === 'load') {
    // Downloads a model now, with progress, so the first real use does not wait for it.
    const loading = request.model === 'speech' ? loadSpeechModel(onProgress) : loadLanguageModel(onProgress);
    loading
      .then(() => post({ id: request.id, type: 'loaded' }))
      .catch((error: unknown) => post({ id: request.id, type: 'error', message: messageOf(error) }));
    return;
  }

  if (request.kind === 'transcribe') {
    // The page has already decoded the song to 16 kHz mono samples, since workers have no audio decoder.
    transcribe(request.audio, onStatus, onProgress)
      .then((segments) => post({ id: request.id, type: 'segments', segments }))
      .catch((error: unknown) => post({ id: request.id, type: 'error', message: messageOf(error) }));
    return;
  }

  finishVerse(request.lyrics, onStatus, (text) => post({ id: request.id, type: 'partial', text }))
    .then((lines) => post({ id: request.id, type: 'lines', lines }))
    .catch((error: unknown) => post({ id: request.id, type: 'error', message: messageOf(error) }));
};

const messageOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));
