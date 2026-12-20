// Finishing a verse in the browser: a small instruction-tuned language model (Qwen2.5 0.5B, 4-bit) through
// transformers.js. The model is downloaded once and cached by the browser. Nothing is sent to a server.
import { pipeline } from '@huggingface/transformers';

type Message = { role: 'system' | 'user' | 'assistant'; content: string };
type Generator = (messages: Message[], options: Record<string, unknown>) => Promise<{ generated_text: Message[] | string }[]>;

const MODEL = 'onnx-community/Qwen2.5-0.5B-Instruct';

let generator: Promise<Generator> | null = null;

const loadGenerator = (onStatus: (text: string) => void): Promise<Generator> => {
  if (generator === null) {
    generator = pipeline('text-generation', MODEL, {
      dtype: 'q4',
      progress_callback: (info: { status?: string; progress?: number }) => {
        if (info.status === 'progress' && typeof info.progress === 'number') {
          onStatus(`Loading the language model: ${Math.round(info.progress)}%`);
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

// Returns the next few lines that continue the lyrics given. Lines that repeat the input are dropped.
export const finishVerse = async (lyrics: string, onStatus: (text: string) => void): Promise<string[]> => {
  const model = await loadGenerator(onStatus);
  onStatus('Writing the next lines...');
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
  const output = await model(messages, { max_new_tokens: 120, do_sample: true, temperature: 0.8, top_p: 0.9 });
  const generated = output[0]?.generated_text;
  const reply = Array.isArray(generated) ? (generated[generated.length - 1]?.content ?? '') : String(generated ?? '');
  const known = new Set(lyrics.split('\n').map((line) => line.trim().toLowerCase()));
  return reply
    .split('\n')
    .map((line) => line.trim().replace(/^[-*\d.)\s]+/, ''))
    .filter((line) => line !== '' && !known.has(line.toLowerCase()))
    .slice(0, 8);
};
