# My Advent of AI Slop entry

A template for [Advent of AI Slop](https://advent-of-slop.quesma.com): one small web page a day, 1 to 24 December
2026, built with any AI tool and published on your own GitHub Pages. One copy of this template per day.

1. **Use this template** (the green button above) to make your own copy. Owner: you. Visibility: public. Name: the
   one shown behind the day's door, such as `advent-of-slop-01-living-fishtank`.
2. Switch on publishing, as below.
3. Tell your coding agent what you want to build, and give it the instructions shown next to the day's idea.

## Publishing

Every push to `main` publishes the page at `https://<you>.github.io/<repository>/`. GitHub needs it switched on
once per repository:

- **Settings > Pages > Source: GitHub Actions**
- or, with the GitHub CLI: `gh api -X POST "repos/{owner}/{repo}/pages" -f build_type=workflow`

If a "Publish" run failed before that, open it in the **Actions** tab and press **Re-run all jobs**.

## More

Step by step, from no GitHub account at all: [how to start](https://advent-of-slop.quesma.com/start/).

It is Vite and TypeScript with pnpm, and a workflow that publishes every push to `main`. What you build is yours
to choose. Details for you and your agent: [AGENTS.md](AGENTS.md).

```sh
pnpm install
pnpm dev      # http://localhost:5173/
pnpm build
```
