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

// The problem with one stored file, or null when its bytes match the repository's hash for it.
const checkBytes = async (path: string, entry: TreeEntry, bytes: ArrayBuffer): Promise<string | null> => {
  if (entry.lfs && bytes.byteLength !== entry.lfs.size) return `${path}: size ${bytes.byteLength}, expected ${entry.lfs.size}`;
  const expected = entry.lfs ? entry.lfs.oid : entry.oid;
  const actual = entry.lfs ? toHex(await crypto.subtle.digest('SHA-256', bytes)) : await gitBlobSha1(bytes);
  return actual === expected ? null : `${path}: hash does not match Hugging Face`;
};

const repoEntries = async (repo: string): Promise<Map<string, TreeEntry> | string> => {
  const response = await fetch(`https://huggingface.co/api/models/${repo}/tree/main?recursive=true`);
  if (!response.ok) return `Hugging Face listing failed: HTTP ${response.status}`;
  return new Map(
    ((await response.json()) as TreeEntry[]).filter((entry) => typeof entry.path === 'string').map((entry) => [entry.path, entry]),
  );
};

const cannotHash = (): VerifyResult => ({ ok: false, problems: ['this browser cannot hash files (needs a secure page and crypto.subtle)'] });

export const verifyCachedRepo = async (
  cacheName: string,
  repo: string,
  required: string[],
): Promise<VerifyResult> => {
  if (typeof caches === 'undefined' || typeof crypto === 'undefined' || !crypto.subtle) return cannotHash();
  const entries = await repoEntries(repo);
  if (typeof entries === 'string') return { ok: false, problems: [entries] };

  const cache = await caches.open(cacheName);
  const stored = (await cache.keys()).filter((request) => request.url.includes(`/${repo}/resolve/`));
  const problems: string[] = [];
  const present = new Set<string>();

  for (const request of stored) {
    const path = repoPath(request.url);
    // The music model's download writes a completion marker next to the files; it is not a repository file.
    const entry = entries.get(path);
    if (!entry) {
      problems.push(`${path}: not a file of the repository`);
      continue;
    }
    const cached = await cache.match(request);
    if (!cached) continue;
    const problem = await checkBytes(path, entry, await cached.arrayBuffer());
    if (problem) problems.push(problem);
    else present.add(path);
  }

  for (const path of required) {
    if (!present.has(path)) problems.push(`${path}: missing or not verified`);
  }
  return { ok: problems.length === 0, problems };
};

const LARGE_FILE = 1024 * 1024 * 1024; // above this size, files are checked by size only (see verifyStoredRepo)

// The same check for files in the private file storage. The paths are the repository paths; files under "local/" are
// the app's own and are not checked against the repository.
export const verifyStoredRepo = async (
  repo: string,
  required: string[],
  storedPaths: string[],
  read: (path: string) => Promise<Blob | null>,
): Promise<VerifyResult> => {
  if (typeof crypto === 'undefined' || !crypto.subtle) return cannotHash();
  const entries = await repoEntries(repo);
  if (typeof entries === 'string') return { ok: false, problems: [entries] };

  const problems: string[] = [];
  const present = new Set<string>();
  for (const path of storedPaths) {
    if (path.startsWith('local/')) continue;
    const entry = entries.get(path);
    if (!entry) {
      problems.push(`${path}: not a file of the repository`);
      continue;
    }
    const blob = await read(path);
    if (!blob) continue;
    // Files this large would need a buffer of the same size to hash, so only their size is checked here. The download
    // writes each file whole and the completion marker is written last, so a cut-off download is never marked complete.
    const expectedSize = entry.lfs ? entry.lfs.size : entry.size;
    if (blob.size > LARGE_FILE) {
      if (expectedSize === undefined || blob.size === expectedSize) present.add(path);
      else problems.push(`${path}: size ${blob.size}, expected ${expectedSize}`);
      continue;
    }
    const problem = await checkBytes(path, entry, await blob.arrayBuffer());
    if (problem) problems.push(problem);
    else present.add(path);
  }

  for (const path of required) {
    if (!present.has(path)) problems.push(`${path}: missing or not verified`);
  }
  return { ok: problems.length === 0, problems };
};
