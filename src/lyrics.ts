// Finishing a verse in the browser: a small instruction-tuned language model (Qwen2.5 0.5B, 4-bit) through
// transformers.js. The model is downloaded once and cached by the browser. Nothing is sent to a server.
import { pipeline, TextStreamer } from '@huggingface/transformers';

type Message = { role: 'system' | 'user' | 'assistant'; content: string };
type Generator = ((messages: Message[], options: Record<string, unknown>) => Promise<{ generated_text: Message[] | string }[]>) & {
  tokenizer: ConstructorParameters<typeof TextStreamer>[0];
};

const MODEL = 'onnx-community/Qwen2.5-0.5B-Instruct';

let generator: Promise<Generator> | null = null;

const loadGenerator = (onProgress: (percent: number, file: string) => void): Promise<Generator> => {
  if (generator === null) {
    generator = pipeline('text-generation', MODEL, {
      dtype: 'q4',
      progress_callback: (info: { status?: string; file?: string; progress?: number }) => {
        if (info.status === 'progress' && typeof info.progress === 'number') {
          onProgress(info.progress, info.file ?? '');
        }
      },
    }) as unknown as Promise<Generator>;
    // A failed load must not stay cached, or every later try would fail the same way.
    generator.catch(() => {
      generator = null;
    });
  }
  return generator;
};

// Downloads the language model now, without writing anything, so the first verse does not wait for it.
export const loadLanguageModel = async (onProgress: (percent: number, file: string) => void): Promise<void> => {
  await loadGenerator(onProgress);
};

// Frees the language model from memory, so that the speech model can be loaded in its place.
export const unloadLanguageModel = async (): Promise<void> => {
  const current = generator;
  generator = null;
  if (current === null) return;
  const loaded = await current.catch(() => null);
  if (loaded !== null) await (loaded as unknown as { dispose?: () => Promise<void> }).dispose?.();
};

// Turns raw model text into clean lyric lines: one per line, no numbering, no blanks.
export const cleanLines = (text: string): string[] =>
  text
    .split('\n')
    .map((line) => line.trim().replace(/^[-*\d.)\s]+/, '').trim())
    .filter((line) => line !== '');

// Returns the next few lines that continue the lyrics given. Lines that repeat the input are dropped.
// While the model writes, onPartial gets the raw text so far, token by token, so the caller can show it at once.
export const finishVerse = async (
  lyrics: string,
  onStatus: (text: string) => void,
  onPartial: (text: string) => void,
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
      content: `Here are the lyrics so far:\n\n${lyrics}\n\nWrite the next 4 lines that finish the last verse, in the same style and rhyme.`,
    },
  ];
  const output = await model(messages, {
    max_new_tokens: 120,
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
    .slice(0, 8);
};
