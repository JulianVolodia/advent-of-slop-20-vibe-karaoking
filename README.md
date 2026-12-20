# Vibe karaoking

A karaoke machine for any song you own. Load an audio or video file from your computer, paste its lyrics, then tap
along once while the song plays to time each line. After that the lines light up as the song goes, with a colour
sweep across the current line. Click a line to jump to it.

Made for [Advent of AI Slop](https://advent-of-slop.quesma.com), day 20, "Vibe karaoking".

The song never leaves the browser: it is read from the local file, and the timing is saved in this browser's local
storage, keyed by the file's name and size. Space plays and pauses while singing, and taps the next line while timing.

## Sources

No external data, pictures, or sounds. The page uses only its own code and the browser's built-in player. The preview
picture was taken from the page itself.

## How it was made

- Model: Claude Haiku 5.5, through Claude Code (the terminal agent).
- Tokens: not counted.
- Stack: Vite and TypeScript, with pnpm.
- Checks: `pnpm build` passes, and the timing, undo, singing and reload flow was run in headless Chrome.

## Commands

```sh
pnpm install
pnpm dev      # http://localhost:5173/
pnpm build
```
