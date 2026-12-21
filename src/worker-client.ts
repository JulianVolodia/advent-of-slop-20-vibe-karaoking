// The page's side of the worker: sends one request and routes its replies to callbacks. The worker is created on
// first use, so nothing is loaded until a model is asked for.
import type { ModelName, Reply, Request } from './worker';
import type { Segment } from './transcribe';

type Callbacks = {
  status?: (text: string) => void;
  partial?: (text: string) => void;
  progress?: (percent: number, file: string) => void;
};

let worker: Worker | null = null;
let nextId = 1;
const waiting = new Map<number, { resolve: (reply: Reply) => void; reject: (error: Error) => void; callbacks: Callbacks }>();

const getWorker = (): Worker => {
  if (worker === null) {
    worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    worker.addEventListener('message', (event: MessageEvent<Reply>) => {
      const reply = event.data;
      const entry = waiting.get(reply.id);
      if (entry === undefined) return;
      if (reply.type === 'status') entry.callbacks.status?.(reply.text);
      else if (reply.type === 'progress') entry.callbacks.progress?.(reply.percent, reply.file);
      else if (reply.type === 'partial') entry.callbacks.partial?.(reply.text);
      else if (reply.type === 'error') {
        waiting.delete(reply.id);
        entry.reject(new Error(reply.message));
      } else {
        waiting.delete(reply.id);
        entry.resolve(reply);
      }
    });
    worker.addEventListener('error', (event: ErrorEvent) => {
      // A crash in the worker fails every request that is still waiting.
      for (const [id, entry] of waiting) {
        waiting.delete(id);
        entry.reject(new Error(event.message || 'The worker stopped'));
      }
      worker = null;
    });
  }
  return worker;
};

const send = (
  message: DistributiveOmit<Request, 'id'>,
  callbacks: Callbacks,
  transfer: Transferable[] = [],
): Promise<Reply> =>
  new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject, callbacks });
    getWorker().postMessage({ ...message, id }, transfer);
  });

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

// Decodes the song on the page (workers cannot decode audio), mixes it to mono and resamples it to 16 kHz.
const decodeTo16kMono = async (file: File): Promise<Float32Array> => {
  const context = new AudioContext({ sampleRate: 16000 });
  try {
    const decoded = await context.decodeAudioData(await file.arrayBuffer());
    const mono = new Float32Array(decoded.length);
    for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
      const samples = decoded.getChannelData(channel);
      for (let i = 0; i < samples.length; i++) mono[i] = (mono[i] ?? 0) + (samples[i] ?? 0) / decoded.numberOfChannels;
    }
    return mono;
  } finally {
    await context.close();
  }
};

export const transcribeInWorker = async (file: File, status: (text: string) => void): Promise<Segment[]> => {
  status('Decoding the song...');
  const audio = await decodeTo16kMono(file);
  const reply = await send(
    { kind: 'transcribe', audio },
    { status, progress: (percent) => status(`Loading the speech model: ${Math.round(percent)}%`) },
    [audio.buffer],
  );
  if (reply.type !== 'segments') throw new Error('Unexpected reply from the worker');
  return reply.segments;
};

export const STOPPED_MESSAGE = 'Stopped by you.';

// Stops the job that is running: every waiting request fails with STOPPED_MESSAGE, and the worker is ended, which
// frees its memory. The next request starts a new worker and loads the model again from the browser's cache.
export const stopWorkerJobs = (): void => {
  for (const [id, entry] of waiting) {
    waiting.delete(id);
    entry.reject(new Error(STOPPED_MESSAGE));
  }
  worker?.terminate();
  worker = null;
};

export const finishVerseInWorker = async (
  lyrics: string,
  status: (text: string) => void,
  partial: (text: string) => void,
  brief = '',
): Promise<string[]> => {
  const reply = await send(
    { kind: 'verse', lyrics, brief },
    { status, partial, progress: (percent) => status(`Loading the language model: ${Math.round(percent)}%`) },
  );
  if (reply.type !== 'lines') throw new Error('Unexpected reply from the worker');
  return reply.lines;
};

// Downloads one of the in-browser models in the worker, reporting its progress file by file.
export const loadModelInWorker = async (model: ModelName, progress: (percent: number, file: string) => void): Promise<void> => {
  const reply = await send({ kind: 'load', model }, { progress });
  if (reply.type !== 'loaded') throw new Error('Unexpected reply from the worker');
};
