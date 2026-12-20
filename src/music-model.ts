// The Stable Audio 3 Medium ONNX files, from Hugging Face. They are downloaded only after the person agrees to the
// licences, and stored in the browser's Cache Storage. Nothing is uploaded.
// Source: https://huggingface.co/innermost47/stable-audio-open-3-medium-onnx (license: Stability AI Community License,
// and Gemma Terms for the text encoder).

const BASE = 'https://huggingface.co/innermost47/stable-audio-open-3-medium-onnx/resolve/main/';
const CACHE = 'music-model-v1';

export const MUSIC_FILES: { name: string; size: number }[] = [
  { name: 'dit.onnx', size: 3878882 },
  { name: 'dit.onnx.data', size: 5813473856 },
  { name: 'dec_dynamic_bf16.onnx', size: 218677278 },
  { name: 'enc_dynamic_bf16.onnx', size: 215532694 },
  { name: 'encoder.onnx', size: 620393530 },
  { name: 'tokenizer.json', size: 34362429 },
];

export const MUSIC_TOTAL_BYTES = MUSIC_FILES.reduce((sum, file) => sum + file.size, 0);

// How many of the files are already stored, so the panel can say whether the model is there.
export const musicModelStored = async (): Promise<boolean> => {
  if (typeof caches === 'undefined') return false;
  const cache = await caches.open(CACHE);
  for (const file of MUSIC_FILES) {
    if ((await cache.match(BASE + file.name)) === undefined) return false;
  }
  return true;
};

// Downloads every file that is not stored yet. The progress is over all files together, in bytes.
export const downloadMusicModel = async (onProgress: (percent: number, file: string) => void): Promise<void> => {
  const cache = await caches.open(CACHE);
  let finished = 0;
  for (const file of MUSIC_FILES) {
    const url = BASE + file.name;
    if ((await cache.match(url)) !== undefined) {
      finished += file.size;
      onProgress((finished / MUSIC_TOTAL_BYTES) * 100, file.name);
      continue;
    }
    const response = await fetch(url);
    if (!response.ok || response.body === null) throw new Error(`${file.name}: HTTP ${response.status}`);
    let received = 0;
    // The bytes go straight from the network into the cache, counted on the way, so the file is never held in memory.
    const counted = response.body.pipeThrough(
      new TransformStream<Uint8Array, Uint8Array>({
        transform(chunk, controller) {
          received += chunk.byteLength;
          onProgress(((finished + received) / MUSIC_TOTAL_BYTES) * 100, file.name);
          controller.enqueue(chunk);
        },
      }),
    );
    await cache.put(url, new Response(counted));
    finished += received;
  }
};

export const clearMusicModel = async (): Promise<void> => {
  await caches.delete(CACHE);
};
