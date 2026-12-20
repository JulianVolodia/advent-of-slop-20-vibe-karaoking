// One loader per downloadable model. Each loader keeps its own state, so the speech, language and music models never
// share a variable, never hand each other their progress, and can be loaded or freed independently.

export interface ModelLoader<T> {
  readonly name: string;
  // Loads the model once. Calls made while it loads share the same promise; a failed load is not kept.
  // onProgress is used only by the call that starts the load.
  load(onProgress?: (percent: number, file: string) => void): Promise<T>;
  // Frees the model from memory and forgets it, so the next load starts again.
  unload(): Promise<void>;
  isLoaded(): boolean;
}

export const createModelLoader = <T>(
  name: string,
  factory: (onProgress: (percent: number, file: string) => void) => Promise<T>,
  dispose?: (value: T) => Promise<void> | void,
): ModelLoader<T> => {
  let current: Promise<T> | null = null;
  return {
    name,
    load(onProgress = () => {}) {
      if (current === null) {
        const started = factory(onProgress);
        current = started;
        started.catch(() => {
          if (current === started) current = null;
        });
      }
      return current;
    },
    async unload() {
      const pending = current;
      current = null;
      if (pending === null) return;
      const value = await pending.catch(() => null);
      if (value !== null && dispose) await dispose(value);
    },
    isLoaded() {
      return current !== null;
    },
  };
};
