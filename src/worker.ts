// Runs the speech and language models off the main thread, so the page stays responsive while they work.
// The page sends a request, and gets back status lines, streamed text, and the final result.
import { transcribe, type Segment } from './transcribe';
import { finishVerse } from './lyrics';

export type Request =
  | { id: number; kind: 'transcribe'; audio: Float32Array }
  | { id: number; kind: 'verse'; lyrics: string };

export type Reply =
  | { id: number; type: 'status'; text: string }
  | { id: number; type: 'partial'; text: string }
  | { id: number; type: 'segments'; segments: Segment[] }
  | { id: number; type: 'lines'; lines: string[] }
  | { id: number; type: 'error'; message: string };

const post = (reply: Reply): void => {
  self.postMessage(reply);
};

self.onmessage = (event: MessageEvent<Request>): void => {
  const request = event.data;
  const onStatus = (text: string): void => post({ id: request.id, type: 'status', text });

  if (request.kind === 'transcribe') {
    // The page has already decoded the song to 16 kHz mono samples, since workers have no audio decoder.
    transcribe(request.audio, onStatus, (percent) => onStatus(`Loading the speech model: ${Math.round(percent)}%`))
      .then((segments) => post({ id: request.id, type: 'segments', segments }))
      .catch((error: unknown) => post({ id: request.id, type: 'error', message: messageOf(error) }));
    return;
  }

  finishVerse(request.lyrics, onStatus, (text) => post({ id: request.id, type: 'partial', text }))
    .then((lines) => post({ id: request.id, type: 'lines', lines }))
    .catch((error: unknown) => post({ id: request.id, type: 'error', message: messageOf(error) }));
};

const messageOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));
