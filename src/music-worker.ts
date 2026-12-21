// The music engine runs here, in a Web Worker, so loading the sessions and making the sound do not freeze the page.
// The weights are read from Cache Storage, which a worker can use too.
import { generateAceMusic, unloadAceEngine } from './music-ace';

export type MusicRequest =
  | { id: number; type: 'generate'; prompt: string; lyrics: string; seconds: number }
  | { id: number; type: 'unload' };

export type MusicReply =
  | { id: number; type: 'stage'; text: string }
  | { id: number; type: 'step'; step: number; total: number }
  | { id: number; type: 'done'; wav: ArrayBuffer; seconds: number }
  | { id: number; type: 'unloaded' }
  | { id: number; type: 'error'; message: string };

const post = (reply: MusicReply): void => {
  self.postMessage(reply);
};

self.onmessage = (event: MessageEvent<MusicRequest>): void => {
  const request = event.data;
  if (request.type === 'unload') {
    unloadAceEngine()
      .then(() => post({ id: request.id, type: 'unloaded' }))
      .catch((error: unknown) => post({ id: request.id, type: 'error', message: String(error) }));
    return;
  }
  generateAceMusic(
    request.prompt,
    request.lyrics,
    request.seconds,
    (text) => post({ id: request.id, type: 'stage', text }),
    (step, total) => post({ id: request.id, type: 'step', step, total }),
  )
    .then(async ({ blob, seconds }) => post({ id: request.id, type: 'done', wav: await blob.arrayBuffer(), seconds }))
    .catch((error: unknown) => post({ id: request.id, type: 'error', message: error instanceof Error ? error.message : String(error) }));
};
