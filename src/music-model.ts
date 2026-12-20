// Music made on the person's own computer: Stable Audio 3 Small runs in tools/stable-audio-server.py, on 127.0.0.1.
// The page only asks it for a clip. Nothing is uploaded, and the model is not downloaded into the browser.

export const MUSIC_SERVER = 'http://127.0.0.1:8787';

// Whether the server is running, and on which device it runs.
export const musicServerStatus = async (): Promise<string | null> => {
  try {
    const response = await fetch(`${MUSIC_SERVER}/health`, { signal: AbortSignal.timeout(3000) });
    if (!response.ok) return null;
    const body = (await response.json()) as { device?: string };
    return body.device ?? 'ready';
  } catch {
    return null;
  }
};

// Asks the server for a WAV clip. The server loads the model once, so the first clip takes a while.
export const generateMusic = async (prompt: string, duration: number): Promise<Blob> => {
  const response = await fetch(`${MUSIC_SERVER}/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt, duration }),
  });
  if (!response.ok) {
    const body = (await response.json().catch(() => ({}))) as { error?: string };
    throw new Error(body.error ?? `HTTP ${response.status}`);
  }
  return response.blob();
};
