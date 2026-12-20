// Vibe karaoking: a song from the person's own computer, their lyrics, and one pass of tapping to time them.
// Everything runs in this browser. The song is read from a local file and never uploaded anywhere.

import { finishVerseInWorker, loadModelInWorker, transcribeInWorker } from './worker-client';
import { generateMusic, musicServerStatus } from './music-model';
import { clearOnnxModel, downloadOnnxModel, generateOnnxMusic, ONNX_CACHE_NAME, ONNX_REPO, onnxModelStored } from './music-onnx';
import { verifyCachedRepo, type VerifyResult } from './verify';
import { buildMelody, renderMelody } from './melody';

type Line = { text: string; start: number | null };
type Saved = { lyrics: string; starts: (number | null)[] };
type View = 'setup' | 'sync' | 'sing';

const $ = <T extends HTMLElement>(selector: string): T => {
  const found = document.querySelector<T>(selector);
  if (found === null) throw new Error(`Missing ${selector} in index.html`);
  return found;
};

const setupView = $<HTMLElement>('#setup');
const syncView = $<HTMLElement>('#sync');
const singView = $<HTMLElement>('#sing');
const player = $<HTMLElement>('#player');
const media = $<HTMLVideoElement>('#media');
const fileInput = $<HTMLInputElement>('#file');
const lyricsInput = $<HTMLTextAreaElement>('#lyrics');
const message = $<HTMLElement>('#setup-message');
const toSyncButton = $<HTMLButtonElement>('#to-sync');
const syncNow = $<HTMLElement>('#sync-now');
const syncNext = $<HTMLElement>('#sync-next');
const syncCount = $<HTMLElement>('#sync-count');
const syncPlay = $<HTMLButtonElement>('#sync-play');
const syncTap = $<HTMLButtonElement>('#sync-tap');
const syncUndo = $<HTMLButtonElement>('#sync-undo');
const syncBack = $<HTMLButtonElement>('#sync-back');
const syncDone = $<HTMLButtonElement>('#sync-done');
const linesView = $<HTMLElement>('#lines');
const playButton = $<HTMLButtonElement>('#play');
const seek = $<HTMLInputElement>('#seek');
const clock = $<HTMLElement>('#clock');
const retimeButton = $<HTMLButtonElement>('#retime');
const newSongButton = $<HTMLButtonElement>('#new-song');

let lines: Line[] = [];
let songKey = '';
let objectUrl: string | null = null;
let currentFile: File | null = null;
let rowEls: HTMLElement[] = [];
let shownIndex = -2;
let raf = 0;

const views: Record<View, HTMLElement> = { setup: setupView, sync: syncView, sing: singView };

const show = (view: View): void => {
  for (const [name, el] of Object.entries(views)) el.hidden = name !== view;
  if (view === 'sync') renderSync();
  if (view === 'sing') renderSing();
};

const say = (text: string): void => {
  message.textContent = text;
};

// Whether the music server on this computer answered the last check; null when it did not.
let musicDevice: string | null = null;
// True only when the in-browser music model is downloaded and its hashes match.
let musicReady = false;

// While one slow job runs (transcribing, finishing the verse, melody, music, loading), the other jobs and the
// lyrics box wait, so one job cannot overwrite what another is writing.
let working = false;
const busy = (on: boolean): void => {
  working = on;
  for (const button of [transcribeButton, finishVerseButton, melodyButton, toSyncButton, stableButton, sampleButton]) {
    button.disabled = on;
  }
  musicGenerate.disabled = on || !musicReady;
  fileInput.disabled = on;
  lyricsInput.readOnly = on;
};

const fmt = (seconds: number): string => {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00';
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
};

const parseLyrics = (text: string): Line[] =>
  text
    .split('\n')
    .map((row) => row.trim())
    .filter((row) => row !== '')
    .map((row) => ({ text: row, start: null }));

const firstUntimed = (): number => {
  const index = lines.findIndex((line) => line.start === null);
  return index === -1 ? lines.length : index;
};

const save = (): void => {
  if (songKey === '') return;
  const data: Saved = { lyrics: lines.map((line) => line.text).join('\n'), starts: lines.map((line) => line.start) };
  try {
    localStorage.setItem(songKey, JSON.stringify(data));
  } catch {
    // Storage is full or turned off: the timing then lasts only until the page is reloaded.
  }
};

const load = (): Saved | null => {
  try {
    const raw = localStorage.getItem(songKey);
    return raw === null ? null : (JSON.parse(raw) as Saved);
  } catch {
    return null;
  }
};

// ---- Song ----

// Loads a song file into the player and restores any timing saved for it. Used by the file picker and the sample.
const loadSong = (file: File): void => {
  currentFile = file;
  if (objectUrl !== null) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  media.src = objectUrl;
  media.classList.remove('audio-only');
  player.hidden = false;
  songKey = `karaoke:${file.name}:${file.size}`;
  // The lyrics box is left as it is: nothing is refilled from an earlier visit, so every transcription is new.
  say(
    lyricsInput.value.trim() === ''
      ? `Loaded ${file.name}. Next: step 2, write the lyrics, transcribe them or make them.`
      : `Loaded ${file.name}. Next: check the lyrics, then press Time the lyrics.`,
  );
};

fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  if (file !== undefined) loadSong(file);
});

// The sample song ships with the page, so it loads like a file picked from the computer.
// The Stable Audio clip ships with the page too: an instrumental made locally with Stable Audio 3 Small.
const stableButton = $<HTMLButtonElement>('#load-stable');
stableButton.addEventListener('click', () => {
  stableButton.disabled = true;
  say('Loading the Stable Audio clip...');
  fetch('./christmas-small.wav')
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.blob();
    })
    .then((blob) => {
      loadSong(new File([blob], 'Stable Audio clip.wav', { type: 'audio/wav' }));
    })
    .catch((error: unknown) => {
      say(`The clip did not load: ${error instanceof Error ? error.message : String(error)}`);
    })
    .finally(() => {
      stableButton.disabled = false;
    });
});

const sampleButton = $<HTMLButtonElement>('#load-sample');
sampleButton.addEventListener('click', () => {
  sampleButton.disabled = true;
  say('Loading the sample song...');
  fetch('./sample-song.mp3')
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.blob();
    })
    .then((blob) => {
      loadSong(new File([blob], 'Jungle Ropes.mp3', { type: 'audio/mpeg' }));
    })
    .catch((error: unknown) => {
      say(`The sample did not load: ${error instanceof Error ? error.message : String(error)}`);
    })
    .finally(() => {
      sampleButton.disabled = false;
    });
});

media.addEventListener('loadedmetadata', () => {
  // Audio files play through a video element with no picture: show a slim control bar instead.
  media.classList.toggle('audio-only', media.videoWidth === 0);
  seek.max = String(media.duration || 0);
  frame();
});
media.addEventListener('durationchange', () => {
  seek.max = String(media.duration || 0);
});

// ---- Timing ----

toSyncButton.addEventListener('click', () => {
  if (objectUrl === null) {
    say('Load a song first: pick a file in step 1, or load one of the two samples.');
    return;
  }
  const parsed = parseLyrics(lyricsInput.value);
  if (parsed.length === 0) {
    say('Add the lyrics first (step 2): paste them, transcribe the song or make a melody.');
    return;
  }
  const saved = load();
  const text = parsed.map((line) => line.text).join('\n');
  lines = parsed.map((line, i) => ({ text: line.text, start: saved !== null && saved.lyrics === text ? (saved.starts[i] ?? null) : null }));
  say('');
  show('sync');
});

// Whisper fills in the lyrics and their start times. They are stored as the saved timing for this song, so
// "Time the lyrics" picks them up and only needs the final check.
const transcribeButton = $<HTMLButtonElement>('#transcribe');

transcribeButton.addEventListener('click', () => {
  if (currentFile === null || songKey === '') {
    say('Load a song first: pick a file in step 1, or load one of the two samples.');
    return;
  }
  if (lyricsInput.value.trim() !== '' && !window.confirm('Replace the lyrics in the box with the transcription?')) return;
  const key = songKey;
  const file = currentFile;
  busy(true);
  say('Starting the transcription. The first run downloads the speech model (about 700 MB).');
  // The speech model runs in a Web Worker, so the page keeps responding while it listens.
  void transcribeInWorker(file, say)
    .then((segments) => {
      if (segments.length === 0) {
        say('Nothing was heard in this song. Paste the lyrics instead.');
        return;
      }
      const text = segments.map((segment) => segment.text).join('\n');
      lyricsInput.value = text;
      const saved: Saved = { lyrics: text, starts: segments.map((segment) => segment.start) };
      try {
        localStorage.setItem(key, JSON.stringify(saved));
      } catch {
        // Storage is full or turned off: the timing lasts only until the page is reloaded.
      }
      say(`Transcribed ${segments.length} lines. Check the text, then press Time the lyrics.`);
    })
    .catch((error: unknown) => {
      say(`Transcription failed: ${error instanceof Error ? error.message : String(error)}`);
    })
    .finally(() => {
      busy(false);
    });
});

// ---- Melody: one note per syllable, rendered to a WAV and loaded as the song, with the line starts saved ----

const melodyButton = $<HTMLButtonElement>('#melody');

melodyButton.addEventListener('click', () => {
  const rawLines = lyricsInput.value.split('\n').map((line) => line.trim());
  if (rawLines.every((line) => line === '')) {
    say('Paste the lyrics first.');
    return;
  }
  const melody = buildMelody(rawLines);
  busy(true);
  say('Rendering the melody. It becomes the loaded song, replacing the current one.');
  renderMelody(melody)
    .then((blob) => {
      loadSong(new File([blob], 'Melody.wav', { type: 'audio/wav' }));
      const text = rawLines.filter((line) => line !== '').join('\n');
      lyricsInput.value = text;
      const saved: Saved = { lyrics: text, starts: melody.starts };
      try {
        localStorage.setItem(songKey, JSON.stringify(saved));
      } catch {
        // Storage is full or turned off: the timing lasts only until the page is reloaded.
      }
      say('Melody ready. Press Time the lyrics: every line already has its start. Then Done, sing.');
    })
    .catch((error: unknown) => {
      say(`The melody did not render: ${error instanceof Error ? error.message : String(error)}`);
    })
    .finally(() => {
      busy(false);
    });
});

// ---- Models: download in advance, with a progress bar, and delete what is stored ----

const progressBox = $<HTMLElement>('#progress');
const progressFill = $<HTMLElement>('#progress-fill');
const progressLabel = $<HTMLElement>('#progress-label');
const musicState = $<HTMLElement>('#music-state');
const musicCheck = $<HTMLButtonElement>('#music-check');
const musicGenerate = $<HTMLButtonElement>('#music-generate');
const musicPrompt = $<HTMLTextAreaElement>('#music-prompt');
const musicSeconds = $<HTMLInputElement>('#music-seconds');
const musicHint = $<HTMLElement>('#music-hint');
const clearCache = $<HTMLButtonElement>('#clear-cache');

const showProgress = (percent: number, label: string): void => {
  progressBox.hidden = false;
  progressFill.style.width = `${Math.min(100, Math.max(0, percent)).toFixed(1)}%`;
  progressLabel.textContent = label;
};

// Whether the music server on this computer answers, and on which device it runs.
const refreshMusicState = async (): Promise<void> => {
  const device = await musicServerStatus();
  musicDevice = device;
  musicState.textContent = musicReady ? 'ready in this browser' : 'model not downloaded';
  musicHint.textContent = musicReady
    ? 'The generated clip replaces the song loaded now.'
    : 'Generate the music needs the music model: download it in Models first.';
  musicGenerate.disabled = working || !musicReady;
};

// Speech and language models: the worker downloads them, and the bar follows the file being downloaded.
// A model counts as downloaded when transformers.js has stored files from its Hugging Face repository.
const MODEL_REPOS: Record<'speech' | 'language', string> = {
  speech: 'onnx-community/whisper-medium-ONNX',
  language: 'onnx-community/Qwen2.5-0.5B-Instruct',
};

// The files each model needs before it counts as downloaded.
const REQUIRED_FILES: Record<'speech' | 'language', string[]> = {
  speech: ['onnx/encoder_model_q4.onnx', 'onnx/decoder_model_merged_q4.onnx', 'tokenizer.json', 'config.json'],
  language: ['onnx/model_q4.onnx', 'tokenizer.json', 'config.json'],
};

const MUSIC_REQUIRED_FILES = [
  'onnx/dit_q4.onnx',
  'onnx/dit_q4_chunk_0.data',
  'onnx/dit_q4_chunk_1.data',
  'onnx/dit_q4_chunk_2.data',
  'onnx/dit_q4_chunk_3.data',
  'onnx/text_encoder_q4.onnx',
  'onnx/text_encoder_q4_chunk_0.data',
  'onnx/text_encoder_q4_chunk_1.data',
  'onnx/text_encoder_q4_chunk_2.data',
  'onnx/decoder_q4.onnx',
  'onnx/decoder_q4_chunk_0.data',
  'onnx/number_conditioner.onnx',
  'tokenizer/tokenizer.json',
];

const modelCached = async (repo: string): Promise<boolean> => {
  if (typeof caches === 'undefined') return false;
  const cache = await caches.open('transformers-cache');
  return (await cache.keys()).some((request) => request.url.includes(repo));
};

const markDownloaded = (button: HTMLButtonElement, done: boolean, idle = 'Download'): void => {
  button.textContent = done ? 'Downloaded' : idle;
  button.disabled = done;
  // Every downloaded model has its own Clear button next to Downloaded.
  const model = button.dataset.model;
  if (model) {
    const clear = document.querySelector<HTMLButtonElement>(`button[data-clear-model="${model}"]`);
    if (clear) clear.hidden = !done;
  }
};

// Removes the files of one Hugging Face repository from the transformers.js cache.
const clearModelFiles = async (repo: string): Promise<void> => {
  const cache = await caches.open('transformers-cache');
  for (const request of await cache.keys()) {
    if (request.url.includes(repo)) await cache.delete(request);
  }
};

// Every model downloads the same way: the bar shows the progress, the files are then checked against their hashes
// on Hugging Face, and only a verified model is marked Downloaded.
type Download = (onProgress: (percent: number, file: string) => void) => Promise<void>;

const runDownload = async (
  name: string,
  button: HTMLButtonElement,
  idle: string,
  download: Download,
  verify: () => Promise<VerifyResult>,
): Promise<void> => {
  button.disabled = true;
  showProgress(0, `${name}: starting...`);
  try {
    await download((percent, file) => showProgress(percent, `${name}: ${file} ${percent.toFixed(0)}%`));
    showProgress(100, `${name}: checking the file hashes...`);
    const result = await verify();
    if (!result.ok) throw new Error(result.problems.slice(0, 3).join('; '));
    markDownloaded(button, true, idle);
    showProgress(100, `${name}: downloaded and verified`);
  } catch (error) {
    markDownloaded(button, false, idle);
    showProgress(0, `${name} not verified: ${error instanceof Error ? error.message : String(error)}`);
  }
};

// On load, a model is shown as Downloaded only when its files are stored and their hashes match.
const refreshModelButtons = async (): Promise<void> => {
  for (const button of document.querySelectorAll<HTMLButtonElement>('button[data-model]')) {
    const model = button.dataset.model === 'language' ? 'language' : 'speech';
    if (!(await modelCached(MODEL_REPOS[model]))) {
      markDownloaded(button, false);
      continue;
    }
    button.textContent = 'Checking...';
    const result = await verifyCachedRepo('transformers-cache', MODEL_REPOS[model], REQUIRED_FILES[model]);
    markDownloaded(button, result.ok);
  }
};

for (const button of document.querySelectorAll<HTMLButtonElement>('button[data-model]')) {
  button.addEventListener('click', () => {
    const model = button.dataset.model === 'language' ? 'language' : 'speech';
    const name = model === 'language' ? 'Language model' : 'Speech model';
    void runDownload(
      name,
      button,
      'Download',
      (onProgress) => loadModelInWorker(model, onProgress),
      () => verifyCachedRepo('transformers-cache', MODEL_REPOS[model], REQUIRED_FILES[model]),
    );
  });
}

void refreshModelButtons();

for (const clear of document.querySelectorAll<HTMLButtonElement>('button[data-clear-model]')) {
  clear.addEventListener('click', () => {
    const model = clear.dataset.clearModel === 'language' ? 'language' : 'speech';
    const name = model === 'language' ? 'Language model' : 'Speech model';
    if (!window.confirm(`Remove the downloaded ${name.toLowerCase()}? It downloads again when needed.`)) return;
    clear.disabled = true;
    clearModelFiles(MODEL_REPOS[model])
      .then(() => showProgress(0, `${name} removed.`))
      .catch((error: unknown) => showProgress(0, `${name} could not be removed: ${error instanceof Error ? error.message : String(error)}`))
      .finally(() => {
        clear.disabled = false;
        void refreshModelButtons();
      });
  });
}

// The in-browser music model: download after consent, show progress, and delete on request.
const onnxConsent = $<HTMLInputElement>('#onnx-consent');
const onnxDownload = $<HTMLButtonElement>('#onnx-download');
const onnxClear = $<HTMLButtonElement>('#onnx-clear');
const onnxState = $<HTMLElement>('#onnx-state');
const onnxProgress = $<HTMLProgressElement>('#onnx-progress');

const MUSIC_IDLE = 'Download the music model';

// Once the model is verified, the consent and download controls are hidden; only the status and Delete remain.
const showMusicDownloadControls = (visible: boolean): void => {
  const consentRow = onnxConsent.closest('label');
  if (consentRow) consentRow.hidden = !visible;
  onnxDownload.hidden = !visible;
  if (!visible) onnxProgress.hidden = true;
};

// The music model is Downloaded only when its files are stored and their hashes match Hugging Face.
const refreshOnnxState = async (): Promise<void> => {
  const stored = await onnxModelStored();
  onnxClear.hidden = !stored;
  onnxClear.disabled = !stored;
  if (!stored) {
    onnxState.textContent = 'not downloaded';
    markDownloaded(onnxDownload, false, MUSIC_IDLE);
    onnxDownload.disabled = !onnxConsent.checked;
    musicReady = false;
    showMusicDownloadControls(true);
    musicGenerate.disabled = true;
    return;
  }
  onnxState.textContent = 'checking the file hashes...';
  const result = await verifyCachedRepo(ONNX_CACHE_NAME, ONNX_REPO, MUSIC_REQUIRED_FILES);
  markDownloaded(onnxDownload, result.ok, MUSIC_IDLE);
  onnxState.textContent = result.ok ? 'Downloaded' : `not verified: ${result.problems.slice(0, 2).join('; ')}`;
  musicReady = result.ok;
  showMusicDownloadControls(!result.ok);
  musicGenerate.disabled = !result.ok;
};

onnxConsent.addEventListener('change', () => {
  void refreshOnnxState();
});

onnxDownload.addEventListener('click', () => {
  if (!onnxConsent.checked) return;
  void runDownload(
    'Music model',
    onnxDownload,
    MUSIC_IDLE,
    (onProgress) =>
      downloadOnnxModel((progress) => {
        const fraction = progress.total > 0 ? progress.loaded / progress.total : 0;
        onProgress(fraction * 100, progress.file);
      }),
    () => verifyCachedRepo(ONNX_CACHE_NAME, ONNX_REPO, MUSIC_REQUIRED_FILES),
  ).finally(() => {
    void refreshOnnxState();
  });
});

onnxClear.addEventListener('click', () => {
  if (!window.confirm('Remove the downloaded music model? It is about 640 MB and downloads again when needed.')) return;
  onnxClear.disabled = true;
  clearOnnxModel()
    .catch((error: unknown) => {
      onnxState.textContent = `Could not remove it: ${error instanceof Error ? error.message : String(error)}`;
    })
    .finally(() => {
      void refreshOnnxState();
    });
});

void refreshOnnxState();

musicCheck.addEventListener('click', () => {
  void refreshMusicState();
});

// The clip is made by the server on this computer and loads into the player like a file picked from the disk.
musicGenerate.addEventListener('click', () => {
  const prompt = musicPrompt.value.trim();
  if (prompt === '') {
    say('Write a music prompt first.');
    return;
  }
  const seconds = Math.min(120, Math.max(5, Number(musicSeconds.value) || 30));
  busy(true);
  say(`Generating ${seconds} s of music. The first clip takes longer, while the model loads.`);
  generateOnnxMusic(prompt, seconds, (step, total) => {
    showProgress((step / total) * 100, `Music: step ${step} of ${total}`);
  })
    .then((blob) => {
      loadSong(new File([blob], 'Generated music.wav', { type: 'audio/wav' }));
      say('Music ready. It is loaded as the song. Next: step 2, the lyrics.');
    })
    .catch((error: unknown) => {
      say(`The music was not made: ${error instanceof Error ? error.message : String(error)}`);
    })
    .finally(() => {
      busy(false);
      void refreshMusicState();
    });
});

clearCache.addEventListener('click', () => {
  // The speech and language models are kept by transformers.js in this cache. Models already loaded in this tab
  // stay in memory until the page is reloaded.
  if (!window.confirm('Delete the downloaded speech and language models? They download again the next time they are needed.')) return;
  void caches.delete('transformers-cache').then((deleted) => {
    showProgress(0, deleted ? 'Speech and language caches cleared. Reload the page to load them again.' : 'Nothing to clear.');
    void refreshModelButtons();
  });
});

void refreshMusicState();

// Adds the next lines of the lyrics written by a small language model. They go after the text in the box, and any
// timing saved for the old text stops matching, so the lyrics are timed again from the start.
const finishVerseButton = $<HTMLButtonElement>('#finish-verse');

finishVerseButton.addEventListener('click', () => {
  const current = lyricsInput.value.trim();
  if (current === '') {
    say('Paste or transcribe some lyrics first. Finish the verse adds lines after them.');
    return;
  }
  busy(true);
  say('Starting the language model. The first run downloads it (about 800 MB).');
  // The language model runs in a Web Worker. The text appears in the box as the model writes it.
  void finishVerseInWorker(current, say, (written) => {
    lyricsInput.value = `${current}\n\n${written}`;
    lyricsInput.scrollTop = lyricsInput.scrollHeight;
  })
    .then((added) => {
      if (added.length === 0) {
        say('No new lines came out. Try again.');
        return;
      }
      lyricsInput.value = `${current}\n\n${added.join('\n')}`;
      say(`Added ${added.length} lines. Check them, then press Time the lyrics.`);
    })
    .catch((error: unknown) => {
      say(`Finishing the verse failed: ${error instanceof Error ? error.message : String(error)}`);
    })
    .finally(() => {
      busy(false);
    });
});

const tap = (): void => {
  const index = firstUntimed();
  const line = lines[index];
  if (line === undefined) return;
  // A tap never goes back in time, even if the play position was moved backwards in between.
  const previous = index > 0 ? (lines[index - 1]?.start ?? 0) : 0;
  line.start = Math.max(previous, Math.round(media.currentTime * 100) / 100);
  save();
  renderSync();
};

const undo = (): void => {
  const timed = lines.map((line, i) => (line.start === null ? -1 : i)).filter((i) => i >= 0);
  const last = timed[timed.length - 1];
  const line = last === undefined ? undefined : lines[last];
  if (line === undefined) return;
  line.start = null;
  save();
  renderSync();
};

const renderSync = (): void => {
  const index = firstUntimed();
  const done = index >= lines.length;
  const current = lines[index - 1];
  syncNow.textContent = index === 0 ? 'Press Play, then tap at the first line.' : (current?.text ?? '');
  syncNext.textContent = done ? 'All lines timed. Press Done to sing.' : (lines[index]?.text ?? '');
  syncCount.textContent = `${Math.min(index, lines.length)} of ${lines.length} timed`;
  syncTap.disabled = done;
  // The primary (pink) button is the next step: Next line while lines are left, then Done.
  syncTap.classList.toggle('primary', !done);
  syncDone.classList.toggle('primary', done);
  syncUndo.disabled = index === 0;
  syncPlay.textContent = media.paused ? 'Play' : 'Pause';
};

syncTap.addEventListener('click', tap);
syncUndo.addEventListener('click', undo);
syncPlay.addEventListener('click', () => {
  if (media.paused) void media.play();
  else media.pause();
});
syncBack.addEventListener('click', () => {
  media.pause();
  show('setup');
});
syncDone.addEventListener('click', () => {
  const untimed = lines.filter((line) => line.start === null).length;
  if (untimed > 0 && !window.confirm(`${untimed} of ${lines.length} lines are not timed yet. Sing anyway?`)) return;
  media.pause();
  show('sing');
});

// ---- Singing ----

const renderSing = (): void => {
  linesView.replaceChildren();
  rowEls = lines.map((line, i) => {
    const row = document.createElement('button');
    row.type = 'button';
    row.className = line.start === null ? 'line untimed' : 'line';
    row.disabled = line.start === null;
    row.title = line.start === null ? 'Not timed yet' : `Jump to ${fmt(line.start)}`;
    row.textContent = line.text;
    row.addEventListener('click', () => {
      if (line.start === null) return;
      media.currentTime = line.start;
      void media.play();
    });
    row.dataset.index = String(i);
    linesView.append(row);
    return row;
  });
  shownIndex = -2;
  frame();
};

// The last line that has started by time t, or -1 before the first one.
const indexAt = (t: number): number => {
  let found = -1;
  lines.forEach((line, i) => {
    if (line.start !== null && line.start <= t) found = i;
  });
  return found;
};

// The start of the next timed line after index: where the current line is meant to end.
const endOf = (index: number): number | null => {
  for (let i = index + 1; i < lines.length; i++) {
    const start = lines[i]?.start;
    if (start !== null && start !== undefined) return start;
  }
  return null;
};

const frame = (): void => {
  if (singView.hidden) return;
  const t = media.currentTime;
  const index = indexAt(t);

  if (index !== shownIndex) {
    shownIndex = index;
    rowEls.forEach((row, i) => {
      const timed = lines[i]?.start !== null;
      row.className = `line${!timed ? ' untimed' : ''}${i === index ? ' current' : i < index ? ' past' : ''}`;
    });
    rowEls[index]?.scrollIntoView({ block: 'center', behavior: 'smooth' });
  }

  const line = lines[index];
  const current = rowEls[index];
  if (line !== undefined && line.start !== null && current !== undefined) {
    const end = endOf(index) ?? line.start + 4;
    const span = end - line.start;
    const share = span <= 0 ? 1 : Math.min(1, Math.max(0, (t - line.start) / span));
    current.style.setProperty('--p', `${(share * 100).toFixed(1)}%`);
  }

  if (document.activeElement !== seek) seek.value = String(t);
  clock.textContent = `${fmt(t)} / ${fmt(media.duration)}`;
  playButton.textContent = media.paused ? 'Play' : 'Pause';
};

const loop = (): void => {
  frame();
  raf = requestAnimationFrame(loop);
};

media.addEventListener('play', () => {
  cancelAnimationFrame(raf);
  loop();
  if (!syncView.hidden) renderSync();
});
for (const name of ['pause', 'ended', 'seeked'] as const) {
  media.addEventListener(name, () => {
    cancelAnimationFrame(raf);
    frame();
    if (!syncView.hidden) renderSync();
  });
}

playButton.addEventListener('click', () => {
  if (media.paused) void media.play();
  else media.pause();
});
seek.addEventListener('input', () => {
  media.currentTime = Number(seek.value);
});
retimeButton.addEventListener('click', () => {
  if (!window.confirm(`Clear the timing of all ${lines.length} lines and time them again?`)) return;
  lines = lines.map((line) => ({ text: line.text, start: null }));
  save();
  media.pause();
  show('sync');
});
newSongButton.addEventListener('click', () => {
  media.pause();
  show('setup');
});

// ---- Keyboard: Space plays and pauses while singing, and taps the next line while timing. ----

document.addEventListener('keydown', (event) => {
  if (event.key !== ' ' || event.repeat) return;
  // In the setup view Space keeps its normal meaning (press a focused button, scroll the page).
  if (syncView.hidden && singView.hidden) return;
  const target = event.target;
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLInputElement) {
    if (target !== seek) return;
  }
  event.preventDefault();
  if (target instanceof HTMLButtonElement) target.blur();
  if (!syncView.hidden) {
    tap();
  } else {
    if (media.paused) void media.play();
    else media.pause();
  }
});

show('setup');
