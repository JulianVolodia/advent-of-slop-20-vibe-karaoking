// The music model's files live in the browser's private file storage (OPFS), under one folder. Cache Storage refuses
// entries of this size in some browsers, so the files are written as streams and read back as File objects, which
// do not load the whole file into memory. Paths are the paths of the Hugging Face repository (for example
// "dit/dit_step_int8pc.onnx"), and the files the app writes itself sit under "local/".
// Writing needs a worker in Firefox, so the download runs in the music worker; reading works in the page too.

const ROOT = 'ace15';

const isNotFound = (error: unknown): boolean => error instanceof DOMException && error.name === 'NotFoundError';

const rootDir = async (create: boolean): Promise<FileSystemDirectoryHandle | null> => {
  try {
    return await (await navigator.storage.getDirectory()).getDirectoryHandle(ROOT, { create });
  } catch (error) {
    if (isNotFound(error)) return null;
    throw error;
  }
};

// The folder that holds a path, or null when it does not exist (and create is false).
const folderOf = async (path: string, create: boolean): Promise<FileSystemDirectoryHandle | null> => {
  let dir = await rootDir(create);
  if (dir === null) return null;
  const folders = path.split('/').slice(0, -1);
  for (const name of folders) {
    try {
      dir = await dir.getDirectoryHandle(name, { create });
    } catch (error) {
      if (isNotFound(error)) return null;
      throw error;
    }
  }
  return dir;
};

const nameOf = (path: string): string => path.split('/').pop() ?? path;

// The stored file at this path, or null when it is not stored.
export const storedFile = async (path: string): Promise<File | null> => {
  const dir = await folderOf(path, false);
  if (dir === null) return null;
  try {
    return await (await dir.getFileHandle(nameOf(path))).getFile();
  } catch (error) {
    if (isNotFound(error)) return null;
    throw error;
  }
};

export const hasStored = async (path: string): Promise<boolean> => (await storedFile(path)) !== null;

// Removes one stored file. A missing file is not an error.
export const removeStored = async (path: string): Promise<void> => {
  const dir = await folderOf(path, false);
  if (dir === null) return;
  try {
    await dir.removeEntry(nameOf(path));
  } catch (error) {
    if (!isNotFound(error)) throw error;
  }
};

// A writer for the path. The file replaces any earlier one only when the writer is closed; an aborted writer leaves
// the earlier file as it was.
export const createStoredWriter = async (path: string): Promise<FileSystemWritableFileStream> => {
  const dir = await folderOf(path, true);
  if (dir === null) throw new Error(`Cannot create ${path}`);
  const handle = await dir.getFileHandle(nameOf(path), { create: true });
  return handle.createWritable();
};

// Every stored file, as its path relative to the model folder.
export const listStored = async (): Promise<string[]> => {
  const root = await rootDir(false);
  return root === null ? [] : walk(root, '');
};

const walk = async (dir: FileSystemDirectoryHandle, prefix: string): Promise<string[]> => {
  const paths: string[] = [];
  for await (const handle of dir.values()) {
    if (handle.kind === 'file') paths.push(prefix + handle.name);
    else paths.push(...(await walk(handle as FileSystemDirectoryHandle, `${prefix}${handle.name}/`)));
  }
  return paths;
};

// Removes the whole model folder. A missing folder is not an error.
export const removeAllStored = async (): Promise<void> => {
  try {
    await (await navigator.storage.getDirectory()).removeEntry(ROOT, { recursive: true });
  } catch (error) {
    if (!isNotFound(error)) throw error;
  }
};
