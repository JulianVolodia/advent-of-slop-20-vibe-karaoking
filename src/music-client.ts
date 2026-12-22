// The page's side of the music worker: sends one request and routes its replies to callbacks. The worker is created
// on first use, so nothing is loaded until the music is asked for.
import type { MusicReply, MusicRequest } from './music-worker';

type Pending = {
  resolve: (reply: MusicReply) => void;
  reject: (error: Error) => void;
  onReply: (reply: MusicReply) => void;
};

let worker: Worker | null = null;
let nextId = 1;
const waiting = new Map<number, Pending>();

const getWorker = (): Worker => {
  if (worker === null) {
    worker = new Worker(new URL('./music-worker.ts', import.meta.url), { type: 'module' });
    worker.addEventListener('message', (event: MessageEvent<MusicReply>) => {
      const reply = event.data;
      const entry = waiting.get(reply.id);
      if (entry === undefined) return;
      entry.onReply(reply);
      if (reply.type === 'error') {
        waiting.delete(reply.id);
        entry.reject(new Error(reply.message));
      } else if (reply.type === 'done' || reply.type === 'unloaded' || reply.type === 'downloaded') {
        waiting.delete(reply.id);
        entry.resolve(reply);
      }
    });
    worker.addEventListener('error', (event: ErrorEvent) => {
      // A crash in the worker fails every request that is still waiting, and the next request starts a new worker.
      for (const [id, entry] of waiting) {
        waiting.delete(id);
        entry.reject(new Error(event.message || 'The music worker stopped'));
      }
      worker = null;
    });
  }
  return worker;
};

// Stops the music being made: the request fails with this message, and the worker is ended, which frees its memory.
// The next request starts a new worker and loads the model again from the browser's cache.
export const stopMusicJob = (): void => {
  for (const [id, entry] of waiting) {
    waiting.delete(id);
    entry.reject(new Error('Stopped by you.'));
  }
  worker?.terminate();
  worker = null;
};

const send = (request: MusicRequest, onReply: (reply: MusicReply) => void): Promise<MusicReply> =>
  new Promise((resolve, reject) => {
    waiting.set(request.id, { resolve, reject, onReply });
    getWorker().postMessage(request);
  });

// Makes the clip in the worker from a style text and the lyrics. The length follows the lyrics.
// The stage text and the diffusion steps are reported as they happen.
export const generateMusicInWorker = async (
  prompt: string,
  lyrics: string,
  seconds: number,
  callbacks: { stage: (text: string) => void; step: (step: number, total: number) => void },
): Promise<{ blob: Blob; seconds: number }> => {
  const id = nextId++;
  const reply = await send({ id, type: 'generate', prompt, lyrics, seconds }, (message) => {
    if (message.type === 'stage') callbacks.stage(message.text);
    else if (message.type === 'step') callbacks.step(message.step, message.total);
  });
  if (reply.type !== 'done') throw new Error('The music worker sent an unexpected reply');
  return { blob: new Blob([reply.wav], { type: 'audio/wav' }), seconds: reply.seconds };
};

// Frees the engine inside the worker. Nothing to do when no worker was ever started.
export const unloadMusicInWorker = async (): Promise<void> => {
  if (worker === null) return;
  const id = nextId++;
  await send({ id, type: 'unload' }, () => {});
};

// Downloads the music model into the browser's file storage, inside the worker. Progress comes as file, loaded, total.
export const downloadMusicInWorker = async (
  onProgress: (progress: { file: string; loaded: number; total: number }) => void,
): Promise<void> => {
  const id = nextId++;
  const reply = await send({ id, type: 'download' }, (message) => {
    if (message.type === 'progress') onProgress({ file: message.file, loaded: message.loaded, total: message.total });
  });
  if (reply.type !== 'downloaded') throw new Error('The music worker sent an unexpected reply');
};
