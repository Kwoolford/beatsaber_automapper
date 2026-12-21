# Handoff: the interactive map toolkit (start here, 2026-12-21)

You are starting a new session whose whole job is the toolkit in `docs/TOOLKIT_PLAN.md`. Read that plan first (one page), then this.
Kyle will not review anything until v1. Don't send him maps or questions; decide, write down why, keep going.

🔴 **Read this before mapping (Kyle, 2026-12-21, after the first v1 run broke it):** the first SO TIRED ROCK map was written by a Python
script and called "ready for your review" without the agent looking at it. That is the exact failure this toolkit exists to end.
You map by hand with the tools (plan principle 6): no script that generates the map, no "ready" before you have gone through every
bar yourself in the score view and preview and fixed what you found, and say plainly what you did and didn't check.

## What Kyle decided on 2026-12-21 (in order)
1. Audited the old ML approach (`docs/audit_2026-12-21_ml_pipeline_and_toolkit.md`): the model never heard the notes (blurred MERT
   embeddings + 10 numbers per slot), saw one 16-beat window at a time, and was tuned against one human map. **ML retraining is out
   of scope.**
2. **No test cases, gates or corruption benches.** *"If you need to rely on test cases I will wait for the next generation of
   models… I do not want to handicap creativity."* An earlier draft of the plan had them; it was rewritten. Don't bring them back,
   and don't turn the existing verdict/judge tools into gates.
3. **DeFormer accepted** (Kyle accepted its licence on Hugging Face). It is the separator for v0.1.
4. He sees version milestones only. v1 = the whole loop on songs of his choice.

## First steps for v0.1 (Ears)
1. Do your harness's own session start first (private machine notes are kept outside this repo).
2. **Install DeFormer in its own environment, never in the automapper's `.venv`:** clone `https://github.com/facebookresearch/DeFormer`
   to `~/repos/DeFormer`; read its code before running it (third-party code, Kyle approved this one). It ships a pixi setup
   (Python 3.12, PyTorch 2.15, CUDA 13.2); pixi is not installed. A uv venv with the same pins is fine.
   - Weights: `facebook/DeFormer` on Hugging Face (`deformer_m.pt` 152.5M is the best listed; `deformer_s.pt` 46M is the fast
     one). The API reported `gated: False` on 2026-12-21; if a download is refused, it needs Kyle's own Hugging Face login, which
     this machine user doesn't have yet: give him the one command `hf auth login`. Don't borrow any other account's token.
   - 🔴 The weights are `.pt` pickle files, which can run code when loaded. Verify them against `checksums.sha256` and load with
     `torch.load(..., weights_only=True)`. If the loader needs `weights_only=False`, stop and inspect before loading.
   - Licence CC-BY-NC 4.0 (code and weights): fine for us and a free toolkit, never for anything sold. Keep Demucs (MIT) as the
     fallback path.
   - 44.1 kHz stereo, 4 s windows with overlap-add. CLI: `separate --ckpt checkpoints/deformer_m.pt song.wav -o separated/`;
     Python: `Separator(load_model(ckpt, device="cuda")).separate(wav, sr)`. If CUDA training/inference misbehaves:
     `DEFORMER_DISABLE_CUDNN=1`.
3. **The GPU may be shared** with other local work. Check `nvidia-smi` before a GPU job; if something else is using it, wait or
   use the CPU. Never stop processes you didn't start.
4. Separate the review songs (`data/eval_songset/`: 1f767, 1f913, 1f333, 1f8d6) and SO TIRED ROCK, listen-check by spectra/energy
   per stem (you can't hear; say what you checked). Then add a `deformer` stem source beside `agent_mapper/stemcache.py`
   (Demucs `htdemucs_6s` today) and feed the per-stem event builders.
5. Build the song score v2: per stem, note events (time, length, pitch, salience); drums as kick/snare/hat/cymbal; vocals with
   pitch and lyric syllable; beats/downbeats/bars; sections and which repeat; energy. One compact cached file per song, readable as
   text by bar range and as arrays. Extend `agent_mapper/score.py` rather than writing a parallel viewer.
6. **Done for v0.1** = on a song you've never seen, open any bar and say what every instrument does there; write what you could
   not perceive into `docs/TOOLKIT_LOG.md`.

## What already exists (reuse; read the top of each file)
| Need | Where |
|---|---|
| Song lanes + map on one timeline (text) | `agent_mapper/score.py` (`--bars a-b`, `to_arrays()`), `READING.md`, `LISTENING.md` |
| Per-stem events, drums, melody, lyrics, sections, chords | `agent_mapper/{events,percussion,melody,lyrics,structure,chords,stemcache}.py`; caches in `outputs/*_cache/` |
| Editing a map by ops | `agent_mapper/mapedit.py` |
| Walls / arcs / chains builders | `agent_mapper/{walls,arcs,chains}.py` |
| Hand flow view, HTML note sheet | `agent_mapper/flowview.py`, `agent_mapper/notesheet.py` |
| Playability facts (parity, effort) | `src/beatsaber_automapper/evaluation/swing_sim.py`, `agent_mapper/effort.py` (show as facts, never gates) |
| A starting sketch, if the agent wants one | `agent_mapper/autobuild.py` (+ `WORKFLOW.md`) |
| Lights | `src/beatsaber_automapper/generation/lighting_rules.py` |
| Writing the map file | `src/beatsaber_automapper/generation/export.py` (v3.3.0 difficulty files; v2.1.0 info) |
| Installing into the game | `scripts/deploy_maps.py --list-dest` / `deploy_maps.py <zip>` |
| Top human maps of the review songs | `data/topmaps/` (reference to study, not a target) |
| The `/buildmap` and `/map` skills | the harness's skills folder (`buildmap`, `map`) |

## Traps
- `TODO.md` has an immutable charter block at the top: don't edit it. The new direction is the ▶️ block just under it.
- `PROGRESS.md` and the automapper memory file are huge (280 KB+): grep them, never read them whole.
- **This repo is public and holds only Beat Saber work.** Never name or describe other projects or apps on the machine, paths
  outside the repo, IPs, accounts or personal details, in files or commit messages. A local pre-commit hook
  (`.git/hooks/pre-commit`, not in the repo) blocks known out-of-scope terms; never bypass it with `--no-verify`. If it fires,
  reword, don't work around it.
- **Commit and push the work** (Kyle, 2026-12-21: the repo is public on purpose, to help the community; a separate repo comes if
  the kit gets good). Standard precautions every time: review `git diff` and `git status`; never commit secrets or tokens, audio,
  song or map files (`data/` and `outputs/` are ignored: keep it so), model weights, `*.bak-*` files, or personal details; commit
  small and descriptive, with tests passing.
- 280 scripts in `scripts/`: most are old measurements. Don't build on one without reading it; prefer `agent_mapper/`.
- Old lessons that still hold: when two entry points wrap one engine, diff their defaults; change a setting and diff the output
  before trusting it; a number about where notes land beats a number about grids.
- Times to Kyle in EST. Kill processes only by saved PID. Back up before editing (`cp f f.bak-YYYY-MM-DD`).

## Log
One dated line per session in `docs/TOOLKIT_LOG.md`: what the agent can now do that it couldn't, and what it still can't perceive.
