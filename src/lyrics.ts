// Finishing a verse in the browser: a small instruction-tuned language model (Qwen2.5 0.5B, 4-bit) through
// transformers.js. The model is downloaded once and cached by the browser. Nothing is sent to a server.
import { pipeline, TextStreamer } from '@huggingface/transformers';
import { createModelLoader } from './model-loader';

type Message = { role: 'system' | 'user' | 'assistant'; content: string };
type Generator = ((messages: Message[], options: Record<string, unknown>) => Promise<{ generated_text: Message[] | string }[]>) & {
  tokenizer: ConstructorParameters<typeof TextStreamer>[0];
};

const MODEL = 'onnx-community/Qwen2.5-0.5B-Instruct';

// The language model has its own loader: it is loaded once, freed on its own, and never shares state with the others.
// WebGPU is tried first (the model writes many times faster on a graphics card); if the browser has no WebGPU
// or it fails, the CPU (WASM) runs it, as before.
const hasWebGPU = (): boolean => typeof navigator !== 'undefined' && 'gpu' in navigator;
const languageLoader = createModelLoader<Generator>(
  'language',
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
        return (await pipeline('text-generation', MODEL, { ...options, device: 'webgpu' as const })) as unknown as Generator;
      } catch {
        // No usable GPU adapter: fall back to the CPU below.
      }
    }
    return (await pipeline('text-generation', MODEL, options)) as unknown as Generator;
  },
  (generator) => (generator as unknown as { dispose?: () => Promise<void> }).dispose?.(),
);

const loadGenerator = (onProgress: (percent: number, file: string) => void): Promise<Generator> =>
  languageLoader.load(onProgress);

// Downloads the language model now, without writing anything, so the first verse does not wait for it.
export const loadLanguageModel = async (onProgress: (percent: number, file: string) => void): Promise<void> => {
  await loadGenerator(onProgress);
};

// Frees the language model from memory, so that the speech model can be loaded in its place.
export const unloadLanguageModel = (): Promise<void> => languageLoader.unload();

// Turns raw model text into clean lyric lines: one per line, no numbering, no blanks.
export const cleanLines = (text: string): string[] =>
  text
    .split('\n')
    .map((line) => line.trim().replace(/^[-*\d.)\s]+/, '').trim())
    .filter((line) => line !== '');

// Returns the next few lines that continue the lyrics given. Lines that repeat the input are dropped.
// While the model writes, onPartial gets the raw text so far, token by token, so the caller can show it at once.
// With a brief (the music prompt), it writes a whole song from it instead of continuing the lyrics given.
export const finishVerse = async (
  lyrics: string,
  onStatus: (text: string) => void,
  onPartial: (text: string) => void,
  brief = '',
): Promise<string[]> => {
  const model = await loadGenerator((percent) => onStatus(`Loading the language model: ${Math.round(percent)}%`));
  onStatus('Writing the next lines...');
  let written = '';
  const streamer = new TextStreamer(model.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (piece: string) => {
      written += piece;
      // Only the lines written so far, formatted one per line; the last one may still be growing.
      onPartial(cleanLines(written).join('\n'));
    },
  });
  const messages: Message[] = [
    {
      role: 'system',
      content:
        'You write song lyrics. Reply with only the new lines, one per line. No titles, no numbering, no commentary.',
    },
    {
      role: 'user',
      content:
        brief === ''
          ? `Here are the lyrics so far:\n\n${lyrics}\n\nWrite the next 4 lines that finish the last verse, in the same style and rhyme.`
          : `Write the lyrics of a song for this brief: ${brief}\n\nTwo verses of four lines and a chorus of four lines, rhyming, in the same mood as the brief. Keep the lines short enough to sing.`,
    },
  ];
  const output = await model(messages, {
    max_new_tokens: brief === '' ? 120 : 260,
    do_sample: true,
    temperature: 0.8,
    top_p: 0.9,
    streamer,
  });
  const generated = output[0]?.generated_text;
  const reply = Array.isArray(generated) ? (generated[generated.length - 1]?.content ?? '') : String(generated ?? '');
  const known = new Set(lyrics.split('\n').map((line) => line.trim().toLowerCase()));
  return cleanLines(reply)
    .filter((line) => !known.has(line.toLowerCase()))
    .slice(0, brief === '' ? 8 : 16);
};
