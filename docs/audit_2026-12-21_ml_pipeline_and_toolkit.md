# Audit: the ML pipeline, the field, and a conversational map toolkit (2026-12-21)

Asked by Kyle 2026-12-21: the note-placement features were poor ("we never reached *extracts every distinct consistent note that
makes up a song* in a format that helps the model learn"); tuning against one ground truth is wrong ("hundreds of correct ways to
map a song, so long as it's consistent"); memory bloat limits the model to a few notes at a time. Audit the approach, rate how to
attack it, research the field, and shape a toolkit where a user tells an agent *this song, this difficulty, this palette, these
notes* and iterates on a first pass.

Measured in this audit unless marked **(estimate)** or **(from the page)**.

> **Superseded the same day (Kyle):** no gates, test cases or automated evaluation (sections 3's gates and 5), and no retrain (D).
> The plan is `TOOLKIT_PLAN.md`: an interactive toolkit for an agent to map with. Sections 1, 2, 4 and 7 still stand as background.

## 1. What the ML model actually hears and sees (measured on `data/processed/28b0a.pt`)

| Field per song | Shape | What it is |
|---|---|---|
| `mix_beat_features`, `drum_beat_features` | 1624 × 768 fp16 each | MERT embeddings mean-pooled to the 1/16 grid (mix, drum stem) |
| `instr_beat_features` | 1624 × 10 | the only explicit instrument information: 10 numbers per slot |
| `structure_features` | 8 × frames | energy / section-style curves |
| `mel_spectrogram` | 80 × 12 343 fp32 | for the onset model |
| labels | onset frames per difficulty | |

About 9-11 MB per song, **59 GB for 5 321 songs**, almost all of it dense embeddings. The layout model trains on **one phrase at
a time: 16 beats, at most 96 slots** (`MAX_PHRASE_SLOTS`), with an optional prefix of the previous phrase's last tokens
(`ctx_len`, default 0). That is the "8-16 notes at a time": the model never sees the song, only a window of blurred embeddings.

The rich, symbolic view (per-stem events, kick/snare/hat, bass and lead pitch, vocal pitch + lyric syllables, sections) **exists**:
the agent suite built it (`outputs/{event,percussion,melody,lyrics,structure,chords,onset}_cache/`, `agent_mapper/score.py`).
It never reached the ML model. Kyle's diagnosis is right: the model was given *a texture of the song*, not *the notes of the song*.

## 2. Ratings of the current approach (0-10: how sound, for the goal "a consistent, beautiful map like the best mappers")

| Axis | ★ | Evidence | Verdict |
|---|---|---|---|
| Song representation | **2** | 768-d MERT pooled per slot + 10 instrument scalars; no note events, pitch or instrument identity in training. V8-0 (2026-06) showed per-instrument event density predicts human density better than our section detector (r 0.41 vs 0.27), and it was never fed in. Outside: the 2026-10 transfer paper found a transcription encoder places note types better than MERT (from the abstract). | **Replace.** The core flaw. |
| Timing grid (1/16, phase search) | **7** | V8-0: the grid holds 94-99 % of human note times; our note times match a human's better than two humans match each other (C2). | **Keep.** |
| Context / memory | **2** | one 16-beat phrase, embeddings at 768 floats per slot; no song-level plan, so repeats can't be mapped consistently (the "copy the chorus" idea, 2026-06-12, was never learnable). | **Replace** with compact tokens + a song-level plan. |
| Objective / evaluation | **2** | per-note F1 against one human map punishes every valid alternative; the verdict bench measures typicality (`audit_2026-09-02`); C1: decode tuning is at its optimum. | **Replace** with song-grounded and consistency measures, multi-reference, Kyle's A/B. |
| Playability / parity tools | **7** | swing sim, parity, effort locator calibrated on 224k human transitions, ABSENCE block. | **Keep**, use as hard constraints in decoding. |
| Data | **5** | 5 321 songs, cohort filters exist (NPS, Expert); several maps per song are available but used as separate samples, not as "many right answers"; no quality weighting (ranked / BeatLeader). | **Re-use** as multi-reference, weight by quality. |
| Agent suite (`/buildmap`, score, mapedit, verdict) | **7** | the strongest asset: reads song and map on one lattice, edits by hand. Limited by the same perception caches (6 Demucs stems). | **Keep**: it becomes the toolkit's editing half. |
| Process | **3** | months on decode knobs and levers ("knobs are dead until proven", C1, C5): optimising the picker of a model that can't see the notes. | Stop knob work; gate each step on one measurement. |

## 3. How we should approach it (options rated)

| Option | ★ | Why |
|---|---|---|
| A. Keep tuning the current model (decode, thresholds, levers) | 1 | C1 says gains need better probabilities; the inputs can't give them. |
| B. **Song score first**: DeFormer stems → per-stem notes → one compact symbolic score, used by the agent AND as the ML input | **9** | Fixes the root (representation); every later step uses it; cheap to gate. |
| C. **Agent-driven toolkit on top** (plan → first pass → conversational edits → lights/colours) | **8** | Uses the suite we already trust; ships something usable before any retrain; matches the charter (first pass is a draft for the loop). |
| D. Retrain: whole-song model on score tokens with a song plan, multi-reference loss, parity-constrained decoding | 7 | The real ML fix, but only after B shows the score is good; ~10k tokens for a whole song is feasible on the 5090 **(estimate)**. |
| E. End-to-end audio model, Mapperatorinator-style, for Beat Saber | 4 | Strongest in osu (219M Whisper, 16 s windows); needs far more data than our 5k songs, and gives no handle for "only map drums". |
| F. Keep F1 vs one human map as the target | 1 | Kyle's point; replace with section 5. |

**Recommended order: B → C → (new evaluation) → D**, each gated on a measurement:
1. **DeFormer PoC (half a day)**: stems + transcription on the review songset (1f767/1f913/1f333/1f8d6) and SO TIRED ROCK.
   Gate: per-stem onsets cover human notes ≥ the current 79 % (±25 ms) / 90 % (±50 ms), and per-stem density predicts human
   density better than r 0.41. Kyle listens to the stems (separation quality is his ear, not a metric).
2. **Song score v2**: one cached, compact file per song (events: time, stem, kind, pitch, length, salience; beats/downbeats;
   sections with repeat ids; energy), a few hundred KB at most **(estimate)**, read by `score.py` and the toolkit.
3. **Toolkit + UI** (section 6) on the agent path, with lights and colour presets.
4. **New evaluation** (section 5), then **D** if B-C hold up.

## 4. DeFormer (Meta, 2026-12, ICLR 2027) — facts from its pages

- 12 stems in one pass: drums, bass, vocals, piano, acoustic guitar, electric guitar, wind, pitched percussion, keys, sitar, sfx,
  strings. 44.1 kHz stereo, 4 s windows with overlap-add (any length).
- 46M (S) and ~153-156M (M / paper) checkpoints; median cSDR 7.88 dB (M) on their held-out set; +1.06 dB over four retrained
  baselines; experts preferred it for quality and bleed (from the pages). VRAM not stated; a 156M model should fit easily
  **(estimate)**. Install via pixi (Python 3.12, PyTorch 2.15, CUDA 13.2).
- 🔴 **Licence: CC-BY-NC 4.0 for code and weights, gated on Hugging Face.** Fine for our own use and a free toolkit; not for anything
  sold. Demucs (MIT) stays the fallback that can ship anywhere.
- What it adds for us: electric vs acoustic guitar vs keys vs piano vs strings (Demucs 6 lumps these into "other" + guitar + piano).
  That matters for metal / rock (lead guitar vs rhythm) and orchestral songs. Unknown until measured: synth leads in EDM (no "synth"
  stem; likely "keys" or "sfx").
- Separation is only half: notes need transcription per stem (basic-pitch is installed; drum kick/snare/hat from our percussion cache
  or a drum transcriber). STRUM (2026-05, Clone Hero) is the published proof of this exact recipe: per-instrument onset +
  pitch tracking after separation, drums F1 0.84, bass 0.69, guitar 0.65, vocals 0.54 at ±100 ms (from the abstract).

## 5. Evaluation without "the one right map"

Rules for every measure: computed against the SONG and the map's own consistency, or against *a set* of human maps, never one.
1. **Hard gates** (already built): parity, vision blocks, swing sim, effort above human p95 at the requested difficulty.
2. **Answered music**: share of salient events in the *chosen* layer that get a note (the plan says which layer: drums, lead,
   vocals), and silence where the music rests. Measured against the song score, not a map.
3. **Consistency**: the same musical figure gets the same pattern family (repeat-aware: chorus 2 ≈ chorus 1 with variation);
   measure pattern-family agreement across repeats of a motif. This is Kyle's "so long as it's consistent", made a number.
4. **Difficulty fidelity**: NPS and swing-intensity within the requested band, per section.
5. **Set-based typicality**: distance to the nearest of K human maps of the same song and difficulty, plus corpus distributions;
   a floor, never the target (`feedback-target-is-best-mappers`).
6. **Kyle's A/B** decides; each disagreement becomes a label. ChartGenEval (2026-07) is the outside reference: corruption-tested
   axes, official chart used only for timing (from the abstract; code not released).

## 6. The toolkit: "this song, this difficulty, this palette, these notes"

A small local web page plus the same functions as MCP/CLI tools, so any agent harness can drive it.

1. **Drop a song** → song score built (DeFormer + transcription, cached). Shows BPM, sections, which instruments carry each
   section.
2. **Suggestions**: each difficulty with an **estimated NPS** (from onset density of the busiest layers and corpus norms per
   difficulty), and where its difficulty would come from (tempo, density, swing angle).
3. **Choices**: difficulty / NPS, **colour palette** (presets + custom left/right colours), **light-show preset** (calm, club,
   concert, strobe-free), and free notes: *"challenge map"*, *"only map drums"*, *"follow the vocals in the chorus"*, *"no walls"*.
4. **Plan**: the agent writes the map plan (what each section follows, density curve, where it breathes and hits) — shown,
   editable, before notes.
5. **First pass** in a minute or two: notes from the plan (existing autobuild path on the new score; later the retrained model),
   walls/arcs/chains, lights and colour events from the preset driven by sections and energy (`lighting_rules.py` today).
6. **See it**: the score view (song lanes beside the map) and an in-browser 3D preview, playable from any bar.
7. **Feedback loop**: click a bar range + say what's wrong (*"too hard here"*, *"the drop needs to hit harder"*, *"these swings
   hurt"*) → the agent edits with `mapedit`, re-checks gates, shows the diff. Repeat until happy → export the zip to the game.

Most of 4-7 exists as agent tools today; new work is the song score, the page, the presets and the lighting/colour layer.

## 7. The field (2026-12)

| Who | What | Status | Takeaway |
|---|---|---|---|
| Beat Sage | closed web automapper (DDC-style two-stage) | old, widely called "soulless" | no structure, no parity model |
| InfernoSaber | open source, 4 models, difficulty knob | active (v2 pipeline; v2 lights not production) | best open Beat Saber mapper; same criticism |
| TopMapper | Patreon project | last post 2025-10 | stalled |
| beatmapai, AutoSaber | web generators | new, no technical detail public | demos, no published method |
| **Mapperatorinator** (osu) | 219M Whisper-style, 16.4 s windows with 50 % prefilled past, conditioning on difficulty / mapper / year / descriptors, in-context timing, LoRA; MaiMod finds map faults | MIT, V31 | the most advanced public system, but osu, windowed, audio-only |
| Transfer learning (2026-10) | frozen transcription encoder (MuScriptor) + decoder | paper | transcription features beat MERT for note types: supports B |
| STRUM (2026-05) | Clone Hero: separation + per-instrument transcription → charts | paper, code placeholder | the per-instrument recipe works |
| ITGPT (2026-07) | DDR / ITG transformer | paper | |
| ChartGenEval (2026-07) | evaluation without target notes | paper | supports section 5 |
| TaikoNation, GenéLive | patterning matters; production use keeps humans in the loop | papers | supports the feedback loop |

**Nobody public combines**, for Beat Saber: a per-instrument symbolic score, song-level consistency, a conversational agent that
plans and edits, and lights/colours from presets. The space is open. Being the best Beat Saber mapper available is a realistic
goal; "revolutionise" depends on Kyle's A/B against top human maps, the same bar as P4b.

Sources: DeFormer https://facebookresearch.github.io/DeFormer/ · https://arxiv.org/abs/2612.27220 · https://huggingface.co/facebook/DeFormer ·
https://github.com/facebookresearch/DeFormer · https://arxiv.org/abs/2610.14955 · https://arxiv.org/abs/2605.12135 ·
https://arxiv.org/abs/2607.12857 · https://arxiv.org/pdf/2607.14148 · https://github.com/OliBomby/Mapperatorinator ·
https://github.com/fred-brenner/InfernoSaber---BeatSaber-Automapper · https://www.patreon.com/topmapper/about · https://auto-saber.vercel.app/ ·
https://vrpupu.com/en/2026/11/beat-saber-custom-songs-quest-ai-map-guide/ · earlier field notes: `docs/research_2026-06-12_fresh_eyes_plan.md`.
