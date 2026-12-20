// Vibe karaoking: a song from the person's own computer, their lyrics, and one pass of tapping to time them.
// Everything runs in this browser. The song is read from a local file and never uploaded anywhere.

import { finishVerseInWorker, loadModelInWorker, transcribeInWorker } from './worker-client';
import { clearOnnxModel, downloadOnnxModel, ONNX_CACHE_NAME, ONNX_REPO, onnxModelStored } from './music-onnx';
import { generateMusicInWorker, unloadMusicInWorker } from './music-client';
import { verifyCachedRepo, type VerifyResult } from './verify';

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
const landingView = $<HTMLElement>('#landing');
const pathView = $<HTMLElement>('#path-screen');
const pathTitle = $<HTMLElement>('#path-title');
const backButton = $<HTMLButtonElement>('#back-to-paths');
const songTopic = $<HTMLInputElement>('#song-topic');

let lines: Line[] = [];
let songKey = '';
let objectUrl: string | null = null;
let currentFile: File | null = null;
let rowEls: HTMLElement[] = [];
let shownIndex = -2;
let raf = 0;

const views: Record<View, HTMLElement> = { setup: setupView, sync: syncView, sing: singView };

// ---- Screens: the landing (three path cards), then one screen per path ----
// The chosen path is kept while the sync and sing views are open, so Back from them lands on the same path screen.
type PathId = 'mine' | 'generated';
const PATH_TITLES: Record<PathId, string> = {
  mine: 'My music + my lyrics',
  generated: 'Generated music and lyrics',
};
const START_TEXT: Record<PathId, string> = {
  mine: 'Start with step 1: choose a song.',
  generated: 'Start with step 1: write the music style.',
};
// The step numbers on each path; the elements with data-step show these.
const STEP_NUMBERS: Record<PathId, Record<string, number>> = {
  mine: { file: 1, lyrics: 2, time: 3 },
  generated: { style: 1, topic: 2, lyrics: 3, generate: 4, time: 5 },
};
let path: PathId | null = null;

const needSongText = (): string =>
  path === 'generated'
    ? `Generate the music first (step ${STEP_NUMBERS.generated.generate ?? 4}).`
    : 'Choose a song first (step 1): pick a file, or load one of the sample songs.';

// Shows the landing (path null) or the chosen path's screen, and only the elements (data-paths) that belong to it.
const renderScreen = (): void => {
  const current = path;
  document.body.dataset.screen = current ?? 'landing';
  landingView.hidden = current !== null;
  pathView.hidden = current === null;
  pathTitle.textContent = current === null ? '' : PATH_TITLES[current];
  for (const el of document.querySelectorAll<HTMLElement>('[data-paths]')) {
    el.hidden = current === null || !(el.dataset.paths ?? '').split(' ').includes(current);
  }
  for (const el of document.querySelectorAll<HTMLElement>('[data-step]')) {
    const n = current === null ? undefined : STEP_NUMBERS[current][el.dataset.step ?? ''];
    el.textContent = n === undefined ? '' : String(n);
  }
};

const reducedMotion = (): boolean => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// Runs a change of screen. With View Transitions the browser cross-fades; otherwise the screen that appears fades in
// and slides up with CSS. Reduced motion skips the animation.
const swapScreen = (update: () => void, animate = true): void => {
  if (!animate || reducedMotion()) {
    update();
    return;
  }
  const doc = document as Document & { startViewTransition?: (callback: () => void) => unknown };
  if (typeof doc.startViewTransition === 'function') {
    doc.startViewTransition(update);
    return;
  }
  update();
  const shown = [landingView, pathView, syncView, singView].find((el) => !el.hidden);
  if (shown === undefined) return;
  shown.classList.remove('enter');
  void shown.offsetWidth;
  shown.classList.add('enter');
  // Only the screen's own animation ends the class; animations of its children bubble up and are ignored.
  const done = (event: AnimationEvent): void => {
    if (event.target !== shown) return;
    shown.classList.remove('enter');
    shown.removeEventListener('animationend', done);
  };
  shown.addEventListener('animationend', done);
};

const show = (view: View, animate = true): void => {
  swapScreen(() => {
    for (const [name, el] of Object.entries(views)) el.hidden = name !== view;
    if (view === 'setup') renderScreen();
    if (view === 'sync') renderSync();
    if (view === 'sing') renderSing();
  }, animate);
};

// Moves to a path screen, or back to the landing (null). The focus goes to the new heading, or back to the card.
const goTo = (next: PathId | null): void => {
  const previous = path;
  swapScreen(() => {
    path = next;
    renderScreen();
    if (next !== null) {
      // With a song already loaded, the message keeps what happened to it instead of the first-step hint.
      if (objectUrl === null) message.textContent = START_TEXT[next];
      pathTitle.focus({ preventScroll: true });
    } else {
      document.querySelector<HTMLElement>(`.path-card[data-path="${previous ?? ''}"]`)?.focus({ preventScroll: true });
    }
  });
};

for (const card of document.querySelectorAll<HTMLButtonElement>('.path-card[data-path]')) {
  card.addEventListener('click', () => {
    const chosen = card.dataset.path;
    if (chosen === 'mine' || chosen === 'generated') goTo(chosen);
  });
}
backButton.addEventListener('click', () => goTo(null));

// The left column under the player shows what is happening, newest first, with the time.
const activity = $<HTMLElement>('#activity');
let lastActivity = '';

const logActivity = (text: string): void => {
  if (text.trim() === '' || text === lastActivity) return;
  lastActivity = text;
  const line = document.createElement('p');
  line.textContent = `${new Date().toLocaleTimeString()}  ${text}`;
  activity.prepend(line);
  while (activity.children.length > 12) activity.lastElementChild?.remove();
};

// The CPU indicator under the player: animated while a job runs, with the time so far and, where the progress is
// known, a rough estimate of what is left (time so far times the share still to go).
const cpuBox = $<HTMLElement>('#cpu');
const cpuLabel = $<HTMLElement>('#cpu-label');
let cpuRunning = false;
let cpuStartedAt = 0;
let cpuText = '';
// Estimated length of the whole job in seconds, set when the progress is known; the countdown runs down from it.
let cpuTotalEstimate: number | null = null;
let cpuTimer = 0;

const formatTime = (seconds: number): string =>
  seconds < 60 ? `${Math.round(seconds)} s` : `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`;

const cpuPaint = (): void => {
  const elapsed = (Date.now() - cpuStartedAt) / 1000;
  const left = cpuTotalEstimate !== null ? Math.max(0, cpuTotalEstimate - elapsed) : null;
  cpuLabel.textContent = `${cpuText} · ${formatTime(elapsed)} so far${left !== null ? `, about ${formatTime(left)} left` : ''}`;
};

const cpuStart = (text: string): void => {
  cpuRunning = true;
  cpuStartedAt = Date.now();
  cpuText = text;
  cpuTotalEstimate = null;
  cpuBox.hidden = false;
  cpuPaint();
  window.clearInterval(cpuTimer);
  cpuTimer = window.setInterval(cpuPaint, 1000);
};

// fraction is the overall share done (0 to 1) when it is known; without it only the time so far is shown.
const cpuUpdate = (text: string, fraction?: number): void => {
  if (!cpuRunning) return;
  cpuText = text;
  if (fraction !== undefined && fraction > 0.02 && fraction < 1) {
    // Whole-job length estimated from the share done so far; between updates the countdown runs down.
    cpuTotalEstimate = (Date.now() - cpuStartedAt) / 1000 / fraction;
  }
  cpuPaint();
};

const cpuStop = (): void => {
  cpuRunning = false;
  window.clearInterval(cpuTimer);
  cpuBox.hidden = true;
};

const say = (text: string): void => {
  message.textContent = text;
  logActivity(text);
};

// True only when the in-browser music model is downloaded and its hashes match.
let musicReady = false;

// While one slow job runs (transcribing, finishing the verse, melody, music, loading), the other jobs and the
// lyrics box wait, so one job cannot overwrite what another is writing.
let working = false;
const busy = (on: boolean): void => {
  working = on;
  for (const button of [transcribeButton, finishVerseButton, lyricsFromPromptButton, toSyncButton, stableButton, jingleButton]) {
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
      ? `Loaded ${file.name}. Next, step 2: get the lyrics. Transcribe the song, write them from the prompt, or paste them.`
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
      say(`The clip did not load: ${error instanceof Error ? error.message : String(error)}. Try again, or choose a file.`);
    })
    .finally(() => {
      stableButton.disabled = false;
    });
});

// Points at "Transcribe the song" after a song is loaded: the button pulses until it is pressed, and the message says why.
const suggestTranscribe = (): void => {
  transcribeButton.classList.add('suggested');
  transcribeButton.scrollIntoView({ behavior: 'smooth', block: 'center' });
  say('Next: press "Transcribe the song" (step 2) to fill the lyrics from the song, or paste your own lyrics.');
};
// The track made with Suno for the "own song" path: it loads like a file picked from the disk.
const jingleButton = $<HTMLButtonElement>('#load-jingle');
jingleButton.addEventListener('click', () => {
  jingleButton.disabled = true;
  say('Loading "Jingle Bells, Jungle Ropes"...');
  fetch('./jingle-bells-jungle-ropes.mp3')
    .then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.blob();
    })
    .then((blob) => {
      loadSong(new File([blob], 'Jingle Bells, Jungle Ropes.mp3', { type: 'audio/mpeg' }));
      suggestTranscribe();
    })
    .catch((error: unknown) => {
      say(`The song did not load: ${error instanceof Error ? error.message : String(error)}. Try again, or choose a file.`);
    })
    .finally(() => {
      jingleButton.disabled = false;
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
    say(needSongText());
    return;
  }
  const parsed = parseLyrics(lyricsInput.value);
  if (parsed.length === 0) {
    say('Add the lyrics first (step 2): paste them, transcribe the song, or write them from the prompt.');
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
// Status from the speech model. A tick (every second while a 15-second part runs) moves the bar and the label only;
// a finished part also goes to the activity log, so the log is not flooded.
// The wave box gets a short title only; the details (percent, song time) go to the bar's label.
// The clock and the time-left estimate start at the first listening part, so loading the model does not skew them.
let listenBegan = false;
const listening = (text: string): void => {
  const found = /(\d+)%/.exec(text);
  const listens = text.startsWith('Listening');
  if (found === null) {
    progressBox.hidden = false;
    progressLabel.textContent = text;
    cpuUpdate(listens ? 'Listening to the song' : text.replace(/\.+.*$/, ''));
    say(text);
    return;
  }
  const value = Number(found[1]);
  const ticking = text.includes(' s on this part');
  progressBox.hidden = false;
  progressFill.style.width = `${Math.min(100, value).toFixed(1)}%`;
  progressLabel.textContent = (text.split('. Latest:')[0] ?? text).trim();
  if (!listens) {
    cpuUpdate(text.split(':')[0] ?? 'Loading', undefined);
  } else {
    if (!listenBegan) {
      cpuStart('Listening to the song');
      listenBegan = true;
    }
    cpuUpdate('Listening to the song', value / 100);
  }
  if (text.startsWith('Listening') && !ticking) logActivity(`Listened to ${value}% of the song`);
  if (value >= 100 && !ticking) setTimeout(() => (progressBox.hidden = true), 2500);
};

const transcribeButton = $<HTMLButtonElement>('#transcribe');
transcribeButton.addEventListener('click', () => transcribeButton.classList.remove('suggested'));

transcribeButton.addEventListener('click', () => {
  if (!requireModel('speech', 'Transcribing needs the Speech model: press Accept, then Download, in Models.')) return;
  if (currentFile === null || songKey === '') {
    say(needSongText());
    return;
  }
  if (lyricsInput.value.trim() !== '' && !window.confirm('Replace the lyrics in the box with the transcription?')) return;
  const key = songKey;
  const file = currentFile;
  busy(true);
  say('Transcribing the song. This can take a few minutes. The first run also downloads the speech model (about 700 MB).');
  // The speech model runs in a Web Worker, so the page keeps responding while it listens.
  cpuStart('Decoding the song');
  listenBegan = false;
  void transcribeInWorker(file, listening)
    .then((segments) => {
      if (segments.length === 0) {
        say('No speech was found in this song. Paste the lyrics instead.');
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
      say(`Transcription failed: ${error instanceof Error ? error.message : String(error)}. Try again, or paste the lyrics.`);
    })
    .finally(() => {
      busy(false);
      cpuStop();
    });
});


// ---- This computer: what the browser reports, so the landing can say what will be fast ----
// Browsers only give rough numbers: RAM is capped (about 8 GB or more), and the GPU is known only by asking WebGPU.

const machineBox = $<HTMLElement>('#machine');
const machineNote = $<HTMLElement>('#machine-note');
const machineChip = (text: string, title: string): HTMLElement => {
  const chip = document.createElement('span');
  chip.className = 'chip';
  chip.textContent = text;
  chip.title = title;
  return chip;
};

const showMachine = async (): Promise<void> => {
  const cores = navigator.hardwareConcurrency || 0;
  const ram = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  const gpuApi = (navigator as unknown as { gpu?: { requestAdapter: () => Promise<unknown | null> } }).gpu;
  let gpuReady = false;
  let gpuText = 'WebGPU: not available';
  if (gpuApi !== undefined) {
    try {
      gpuReady = (await gpuApi.requestAdapter()) !== null;
      gpuText = gpuReady ? 'WebGPU: ready' : 'WebGPU: no GPU adapter';
    } catch {
      gpuText = 'WebGPU: error';
    }
  }
  machineBox.replaceChildren(
    machineChip(`CPU: ${cores || 'unknown'} cores`, 'Logical processor cores reported by the browser.'),
    machineChip(
      ram !== undefined ? `RAM: ${ram} GB or more` : 'RAM: not reported',
      'The browser caps this figure, so it is a minimum, not the exact amount.',
    ),
    machineChip(gpuText, 'WebGPU lets the speech model use the graphics card.'),
  );
  machineNote.textContent = gpuReady
    ? '🎄 Speech and lyrics will use the GPU: noticeably faster. 🔥'
    : 'Speech and lyrics will run on the CPU: a song can take several minutes.';
};
void showMachine();

// Safari (and the iOS browsers, which all use its engine) is not tested, so the page says so plainly at the top.
const isSafari = (): boolean => {
  const ua = navigator.userAgent;
  return /Safari/.test(ua) && !/Chrome|Chromium|CriOS|Edg|OPR|Android/.test(ua);
};
if (isSafari()) $<HTMLElement>('#browser-note').hidden = false;

// ---- Models: download in advance, with a progress bar, and delete what is stored ----

const progressBox = $<HTMLElement>('#progress');
const progressFill = $<HTMLElement>('#progress-fill');
const progressLabel = $<HTMLElement>('#progress-label');
const musicGenerate = $<HTMLButtonElement>('#music-generate');
const musicPrompt = $<HTMLTextAreaElement>('#music-prompt');
const musicSeconds = $<HTMLInputElement>('#music-seconds');
const musicHint = $<HTMLElement>('#music-hint');

// overall: true when the percentage is the share of the whole job, so the estimate of the time left is meaningful.
const showProgress = (percent: number, label: string, overall = false): void => {
  progressBox.hidden = false;
  progressFill.style.width = `${Math.min(100, Math.max(0, percent)).toFixed(1)}%`;
  progressLabel.textContent = label;
  // Percentages change many times a second; the log keeps only the step, not each percentage.
  logActivity(label.replace(/\s*\d+%$/, ''));
  cpuUpdate(label.replace(/\s*\d+%$/, ''), overall ? percent / 100 : undefined);
};

// Generate is enabled once the music model is downloaded and its hashes match.
const refreshMusicState = (): void => {
  musicHint.textContent = musicReady
    ? 'Generating replaces the song loaded now.'
    : 'Generating needs the music model: download it in Models first.';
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
  'onnx/text_encoder_q4_chunks.json',
  'onnx/dit_q4_chunks.json',
  'onnx/decoder_q4_chunks.json',
  'onnx/number_conditioner_chunks.json',
  'tokenizer/tokenizer.json',
  'tokenizer/tokenizer_config.json',
];

const modelCached = async (repo: string): Promise<boolean> => {
  if (typeof caches === 'undefined') return false;
  const cache = await caches.open('transformers-cache');
  return (await cache.keys()).some((request) => request.url.includes(repo));
};

// Each model row is: Accept, then Download, then (once verified) Downloaded & Verified and Clear.
// Accept is per visit: it is needed before the download starts, and it is remembered only while the page is open.
const accepted: Record<string, boolean> = {};
// A model may be fetched or loaded only after Accept. A verified model counts too, since the memory of Accept is lost on reload.
const modelAllowed = (model: string): boolean =>
  accepted[model] === true ||
  document.querySelector<HTMLButtonElement>(`button[data-model="${model}"]`)?.dataset.state === 'verified';

// The Models panel can be folded into three chips with tooltips. Clicking a button that needs a model opens it again.
const modelsPanel = $<HTMLElement>('#models');
const modelsToggle = $<HTMLButtonElement>('#models-toggle');
modelsToggle.addEventListener('click', () => {
  const collapsed = modelsPanel.classList.toggle('collapsed');
  modelsToggle.textContent = collapsed ? 'Show' : 'Hide';
  modelsToggle.setAttribute('aria-expanded', String(!collapsed));
});

// Gate for a step that needs a model. When the model is not accepted, nothing is downloaded: the page says what is
// needed and points at that model's button in Models.
const requireModel = (model: 'speech' | 'language', message: string): boolean => {
  if (modelAllowed(model)) return true;
  if (modelsPanel.classList.contains('collapsed')) modelsToggle.click();
  const button = document.querySelector<HTMLButtonElement>(`button[data-model="${model}"]`);
  button?.classList.add('suggested');
  button?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  setTimeout(() => button?.classList.remove('suggested'), 6000);
  say(message);
  return false;
};

const markDownloaded = (button: HTMLButtonElement, done: boolean, idle = 'Download'): void => {
  const model = button.dataset.model ?? '';
  button.dataset.state = done ? 'verified' : 'idle';
  button.classList.remove('armed');
  // Verified shows two labels: the hover or long press swaps them, and the clear control is used from the button.
  if (done) {
    button.innerHTML = '<span class="verified-text">Verified</span><span class="clear-text">Clear</span>';
  } else {
    // One button walks through Accept, Download, Downloaded, Verifying and Verified.
    button.textContent = accepted[model] ? idle : 'Accept';
  }
  // Enabled in every resting state: Accept, Download, or Verified (a click on Verified clears the model).
  button.disabled = false;
  const accept = document.querySelector<HTMLButtonElement>(`[data-accept="${model}"]`);
  if (accept) {
    accept.hidden = done;
    accept.disabled = accepted[model] === true;
    accept.textContent = accepted[model] === true ? 'Accepted' : 'Accept';
  }
  // The separate Clear buttons stay hidden; the verified button does their job.
  const clear = document.querySelector<HTMLButtonElement>(`[data-clear-model="${model}"]`);
  if (clear) clear.hidden = true;
};

// A verified model's button clears it. A click that ends a long press only shows Clear, so it is ignored once.
const ignoreNextClick = new WeakSet<HTMLButtonElement>();

const handleVerifiedClick = (button: HTMLButtonElement): boolean => {
  if (button.dataset.state !== 'verified') return false;
  if (ignoreNextClick.delete(button)) return true;
  const model = button.dataset.model ?? '';
  const clear = model === 'music' ? onnxClear : document.querySelector<HTMLButtonElement>(`button[data-clear-model="${model}"]`);
  clear?.click();
  return true;
};

// A long press (0.5 s) on a verified model turns it red and shows Clear, for touch screens without hover.
const armLongPress = (button: HTMLButtonElement): void => {
  let timer = 0;
  button.addEventListener('pointerdown', () => {
    ignoreNextClick.delete(button);
    window.clearTimeout(timer);
    timer = window.setTimeout(() => {
      if (button.dataset.state !== 'verified') return;
      button.classList.add('armed');
      ignoreNextClick.add(button);
    }, 500);
  });
  button.addEventListener('pointerup', () => window.clearTimeout(timer));
  button.addEventListener('pointercancel', () => window.clearTimeout(timer));
  button.addEventListener('pointerleave', (event) => {
    window.clearTimeout(timer);
    if (event.pointerType === 'mouse') button.classList.remove('armed');
  });
  // Tapping anywhere else drops the long-press state.
  document.addEventListener('pointerdown', (event) => {
    if (!button.contains(event.target as Node)) button.classList.remove('armed');
  });
};

// The page opened on Accept: the licence of the model that will be downloaded.
const LICENCE_PAGES: Record<string, string> = {
  speech: 'https://huggingface.co/openai/whisper-medium',
  language: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct',
  music: 'https://huggingface.co/lsb/stable-audio-3-small-music-onnx',
};

// Accept opens the model's licence page; the same button then reads Download.
const acceptModel = (button: HTMLButtonElement): void => {
  const model = button.dataset.model ?? '';
  accepted[model] = true;
  window.open(LICENCE_PAGES[model], '_blank', 'noopener');
  markDownloaded(button, false, button.dataset.idle ?? 'Download');
  // Debounce: the button stays off for one second, so a second click right after Accept cannot start the download.
  button.disabled = true;
  window.setTimeout(() => {
    if (button.dataset.state !== 'verified') button.disabled = false;
  }, 1000);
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
  cpuStart(`Downloading ${name.toLowerCase()}`);
  try {
    await download((percent, file) =>
      showProgress(percent, `${name}: ${file} ${percent.toFixed(0)}%`, name === 'Music model'),
    );
    button.textContent = 'Downloaded';
    showProgress(100, `${name}: checking the file hashes...`);
    button.textContent = 'Verifying';
    const result = await verify();
    if (!result.ok) throw new Error(result.problems.slice(0, 3).join('; '));
    markDownloaded(button, true, idle);
    showProgress(100, `${name}: downloaded and verified`);
    cpuStop();
    // The finished bar would look like work still running, so it hides after a moment.
    window.setTimeout(() => {
      progressBox.hidden = true;
    }, 2500);
  } catch (error) {
    markDownloaded(button, false, idle);
    showProgress(0, `${name} not verified: ${error instanceof Error ? error.message : String(error)}. Click Download to try again.`);
    cpuStop();
  }
};

// On load, a model is shown as Downloaded only when its files are stored and their hashes match.
const refreshModelButtons = async (): Promise<void> => {
  // The music button has its own handling below; this loop is only for the speech and language buttons.
  for (const button of document.querySelectorAll<HTMLButtonElement>('button[data-model]:not([data-model="music"])')) {
    const model = button.dataset.model === 'language' ? 'language' : 'speech';
    if (!(await modelCached(MODEL_REPOS[model]))) {
      markDownloaded(button, false);
      continue;
    }
    button.textContent = 'Checking...';
    button.disabled = true;
    const result = await verifyCachedRepo('transformers-cache', MODEL_REPOS[model], REQUIRED_FILES[model]);
    markDownloaded(button, result.ok);
  }
};

for (const button of document.querySelectorAll<HTMLButtonElement>('button[data-model]:not([data-model="music"])')) {
  armLongPress(button);
  button.addEventListener('click', () => {
    if (handleVerifiedClick(button)) return;
    if (!accepted[button.dataset.model ?? '']) {
      acceptModel(button);
      return;
    }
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
const onnxDownload = $<HTMLButtonElement>('#onnx-download');
const onnxClear = $<HTMLButtonElement>('#onnx-clear');
const onnxState = $<HTMLElement>('#onnx-state');
const onnxProgress = $<HTMLProgressElement>('#onnx-progress');

const MUSIC_IDLE = 'Download';

// The music model is Downloaded & Verified only when its files are stored and their hashes match Hugging Face.
const refreshOnnxState = async (): Promise<void> => {
  const stored = await onnxModelStored();
  onnxClear.hidden = true;
  onnxClear.disabled = !stored;
  if (!stored) {
    markDownloaded(onnxDownload, false, MUSIC_IDLE);
    musicReady = false;
    musicGenerate.disabled = true;
    return;
  }
  onnxDownload.textContent = 'Checking...';
  onnxDownload.disabled = true;
  const result = await verifyCachedRepo(ONNX_CACHE_NAME, ONNX_REPO, MUSIC_REQUIRED_FILES);
  markDownloaded(onnxDownload, result.ok, MUSIC_IDLE);
  if (!result.ok) showProgress(0, `Music model not verified: ${result.problems.slice(0, 2).join('; ')}. Click Download to fetch it again.`);
  musicReady = result.ok;
  musicGenerate.disabled = !result.ok;
};

armLongPress(onnxDownload);
onnxDownload.addEventListener('click', () => {
  if (handleVerifiedClick(onnxDownload)) return;
  if (!accepted.music) {
    acceptModel(onnxDownload);
    return;
  }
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
  unloadMusicInWorker()
    .then(() => clearOnnxModel())
    .catch((error: unknown) => {
      onnxState.textContent = `Could not remove the music model: ${error instanceof Error ? error.message : String(error)}. Try again.`;
    })
    .finally(() => {
      void refreshOnnxState();
    });
});

void refreshOnnxState();

// The clip is made in this browser and loads into the player like a file picked from the disk.
// The grid the lyrics are placed on: a short intro, then one line every LINE_SECONDS.
const INTRO_SECONDS = 4;
const LINE_SECONDS = 2.6;
const gridStarts = (count: number): number[] => Array.from({ length: count }, (_, i) => INTRO_SECONDS + i * LINE_SECONDS);
const gridLength = (count: number): number => Math.min(120, Math.ceil(INTRO_SECONDS + count * LINE_SECONDS + 2));

musicGenerate.addEventListener('click', () => {
  const prompt = musicPrompt.value.trim();
  if (prompt === '') {
    say('Write a music prompt first, describing the sound you want.');
    return;
  }
  // With lyrics in the box, the clip is as long as they need, and each line starts on a steady grid in it.
  const written = parseLyrics(lyricsInput.value);
  const seconds = written.length > 0 ? gridLength(written.length) : Math.min(120, Math.max(5, Number(musicSeconds.value) || 30));
  musicSeconds.value = String(seconds);
  busy(true);
  say(`Generating ${seconds} s of music. This can take a few minutes; the first clip is slower while the model loads.`);
  cpuStart('Making the music');
  generateMusicInWorker(prompt, seconds, {
    stage: (text) => {
      logActivity(text);
      cpuUpdate(text);
    },
    step: (step, total) => showProgress((step / total) * 100, `Music: step ${step} of ${total}`, true),
  })
    .then((blob) => {
      loadSong(new File([blob], 'Generated music.wav', { type: 'audio/wav' }));
      if (written.length === 0) {
        say('Music ready. It is loaded as the song. Next: step 2, the lyrics.');
        return;
      }
      // The lines are placed on the grid and saved with this song, so the singing view is in step with the music.
      const starts = gridStarts(written.length);
      lines = written.map((line, i) => ({ text: line.text, start: starts[i] ?? null }));
      save();
      say(`Music ready. The ${written.length} lines start every ${LINE_SECONDS} s on the grid. Press Time the lyrics to adjust them.`);
    })
    .catch((error: unknown) => {
      say(`The music was not made: ${error instanceof Error ? error.message : String(error)}. Try again, or change the prompt.`);
    })
    .finally(() => {
      busy(false);
      cpuStop();
      // The finished music leaves the step bar behind; hide it so it does not look like work still running.
      progressBox.hidden = true;
      refreshMusicState();
    });
});

refreshMusicState();

// Adds the next lines of the lyrics written by a small language model. They go after the text in the box, and any
// timing saved for the old text stops matching, so the lyrics are timed again from the start.
const finishVerseButton = $<HTMLButtonElement>('#finish-verse');

const lyricsFromPromptButton = $<HTMLButtonElement>('#lyrics-from-prompt');

// Writes a whole song from the music prompt: the lyrics box fills in as the language model writes them.
lyricsFromPromptButton.addEventListener('click', () => {
  if (!requireModel('language', 'Writing lyrics needs the Language model: press Accept, then Download, in Models.')) return;
  const style = musicPrompt.value.trim();
  if (style === '') {
    say('Write a music style first: the lyrics are written from it.');
    return;
  }
  // The topic is optional: with one, the brief names it first, so the lyrics are about it.
  const topic = songTopic.value.trim();
  const brief = topic === '' ? style : `Topic: ${topic}. Style: ${style}.`;
  busy(true);
  cpuStart('Writing the lyrics');
  say('Starting the language model. The first run also downloads it (about 800 MB), which can take a while.');
  void finishVerseInWorker(
    '',
    say,
    (written) => {
      lyricsInput.value = written;
      lyricsInput.scrollTop = lyricsInput.scrollHeight;
    },
    brief,
  )
    .then((lines) => {
      if (lines.length === 0) {
        say('No lyrics came out. Try again, or change the music prompt.');
        return;
      }
      lyricsInput.value = lines.join('\n');
      say(`Wrote ${lines.length} lines from the prompt. Check them, then press Time the lyrics.`);
    })
    .catch((error: unknown) => {
      say(`Writing the lyrics failed: ${error instanceof Error ? error.message : String(error)}. Try again, or paste the lyrics.`);
    })
    .finally(() => {
      busy(false);
      cpuStop();
    });
});

finishVerseButton.addEventListener('click', () => {
  if (!requireModel('language', 'Finishing the verse needs the Language model: press Accept, then Download, in Models.')) return;
  const current = lyricsInput.value.trim();
  if (current === '') {
    say('Add some lyrics first: paste them or transcribe the song. Finish the verse adds lines after them.');
    return;
  }
  busy(true);
  say('Starting the language model. The first run also downloads it (about 800 MB), which can take a while.');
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
      say(`Finishing the verse failed: ${error instanceof Error ? error.message : String(error)}. Try again.`);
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
  syncNow.textContent = index === 0 ? 'Press Play, then tap Next line as the first line starts.' : (current?.text ?? '');
  syncNext.textContent = done ? 'All lines are timed. Press Done, sing.' : (lines[index]?.text ?? '');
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
    // A seek can finish while the song is still playing (clicking a line does this): the highlight must keep moving then.
    if (!media.paused && !media.ended) loop();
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
  // Timing again means from the very start of the song.
  media.currentTime = 0;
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

show('setup', false);
