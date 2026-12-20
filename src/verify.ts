// Checks that the files stored in a cache are exactly the files of a Hugging Face repository. Each stored file is
// hashed and compared with the hash Hugging Face publishes for it: SHA-256 for files in Git LFS, the git blob
// SHA-1 for the others. A model counts as downloaded only when every required file is present and matches.

type TreeEntry = { path: string; oid: string; size?: number; lfs?: { oid: string; size: number } };

export interface VerifyResult {
  ok: boolean;
  problems: string[];
}

const toHex = (buffer: ArrayBuffer): string =>
  Array.from(new Uint8Array(buffer), (byte) => byte.toString(16).padStart(2, '0')).join('');

// The git blob hash is the SHA-1 of "blob <size>\0" followed by the content.
const gitBlobSha1 = async (bytes: ArrayBuffer): Promise<string> => {
  const header = new TextEncoder().encode(`blob ${bytes.byteLength}\0`);
  const joined = new Uint8Array(header.length + bytes.byteLength);
  joined.set(header, 0);
  joined.set(new Uint8Array(bytes), header.length);
  return toHex(await crypto.subtle.digest('SHA-1', joined));
};

const repoPath = (url: string): string => {
  const marker = '/resolve/main/';
  const index = url.indexOf(marker);
  if (index < 0) return '';
  return decodeURIComponent(new URL(url).pathname.slice(new URL(url).pathname.indexOf(marker) + marker.length));
};

export const verifyCachedRepo = async (
  cacheName: string,
  repo: string,
  required: string[],
): Promise<VerifyResult> => {
  if (typeof caches === 'undefined' || typeof crypto === 'undefined' || !crypto.subtle) {
    return { ok: false, problems: ['this browser cannot hash files (needs a secure page and crypto.subtle)'] };
  }
  const response = await fetch(`https://huggingface.co/api/models/${repo}/tree/main?recursive=true`);
  if (!response.ok) return { ok: false, problems: [`Hugging Face listing failed: HTTP ${response.status}`] };
  const entries = new Map(
    ((await response.json()) as TreeEntry[]).filter((entry) => typeof entry.path === 'string').map((entry) => [entry.path, entry]),
  );

  const cache = await caches.open(cacheName);
  const stored = (await cache.keys()).filter((request) => request.url.includes(`/${repo}/resolve/`));
  const problems: string[] = [];
  const present = new Set<string>();

  for (const request of stored) {
    const path = repoPath(request.url);
    // The music model's download writes a completion marker next to the files; it is not a repository file.
    if (path.endsWith('__sa3_complete__.json')) continue;
    const entry = entries.get(path);
    if (!entry) {
      problems.push(`${path}: not a file of the repository`);
      continue;
    }
    const cached = await cache.match(request);
    if (!cached) continue;
    const bytes = await cached.arrayBuffer();
    const expected = entry.lfs ? entry.lfs.oid : entry.oid;
    if (entry.lfs && bytes.byteLength !== entry.lfs.size) {
      problems.push(`${path}: size ${bytes.byteLength}, expected ${entry.lfs.size}`);
      continue;
    }
    const actual = entry.lfs ? toHex(await crypto.subtle.digest('SHA-256', bytes)) : await gitBlobSha1(bytes);
    if (actual !== expected) problems.push(`${path}: hash does not match Hugging Face`);
    else present.add(path);
  }

  for (const path of required) {
    if (!present.has(path)) problems.push(`${path}: missing or not verified`);
  }
  return { ok: problems.length === 0, problems };
};
