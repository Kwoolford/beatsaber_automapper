# The map toolkit: start here

**Agents: the skill is `skills/buildmap/SKILL.md`** (link or copy it into your harness's skills folder).

**New here? Read `MAPPING_GUIDE.md` first:** how to map by hand with these tools, and the mistakes already made.

An AI agent maps a Beat Saber song by hand, and a person steers it from a web page. The plan is in
`TOOLKIT_PLAN.md`; what each version can and can't do is in `TOOLKIT_LOG.md`.

**Current work (2026-12-21): toolkit overhaul. Resume at `HANDOFF_2026-12-21b_overhaul.md`.** Kyle rated the SO TIRED Expert+ intro 1.5/10; no new map goes to him until the overhaul is done and confidence is 9.5/10.

## For the person
```
python agent_mapper/hear.py SONG                        # START HERE: the role map, who leads, drives and returns in every section
python agent_mapper/hear.py SONG 13-16 [VOICE] [--png]  # open a section, or every single sound of one voice, or look at it
python agent_mapper/hear.py SONG --plan                 # the plan sheet to fill in before the first note
python agent_mapper/session.py <id> hear [13-16]        # which sound does every cut play, and what of the lead is left out
python agent_mapper/ear_score.py [roles] ; ear_follow.py # how good the ears are: known songs, human maps
python agent_mapper/page.py serve          # open http://127.0.0.1:8099
```
1. Drop a song on the page, or pick one. The first time a song is read, it takes a few minutes: it is
   separated into 12 instruments and transcribed.
2. Read "How hard could it be?" and pick a difficulty, about how many notes per second, colours, lights and
   environment. Add anything else in your own words ("only map the drums", "follow the vocals").
3. **Ask the agent.** An agent session has to be running and reading its inbox (below).
4. When the agent's reply says it's ready, read its plan, open the preview from any bar, and mark the
   bars that feel wrong ("27-30: too samey"). The agent edits and replies. Repeat.
5. **Export zip** or **Install into the game** (into the game's CustomLevels via `scripts/deploy_maps.py`).

## For the agent (any harness)
CLI, or the same tools over MCP: `claude mcp add beatsaber-toolkit -- .venv/bin/python agent_mapper/mcp_server.py`.
```
python agent_mapper/page.py inbox                      # what the user asked for or said
python agent_mapper/songscore.py <song>                # hear: one row per bar (sections, energy, instruments)
python agent_mapper/session.py MAP.zip check 33-40 --diff Hard   # read ANY map file (or installed folder) with every reading view
python agent_mapper/songscore.py <song> --bars 33-36   #       every instrument on 1/16 cells
                                                       #       <song> = a file, a name in data/test_songs, or a published map's id (its audio only)
                                                       #       a band that wanders in tempo is followed (tempomap.py); the grid line says so
python agent_mapper/official.py list | <level>         # a level built into Beat Saber as a study map (local only); start with `heavyweight`, the 10/10 reference
python agent_mapper/songscore.py <song> --grid try      #       the beat reads half, double or shifted? candidates; then --grid BPM@SECONDS,
                                                       #       or --grid auto to undo (handgrid.py). Before `session.py new`
python agent_mapper/session.py new <song> --diff Expert
python agent_mapper/session.py <id> plan --set "…"     # your vision and section plan, first
python agent_mapper/session.py <id> do --file seg.txt --why "…"   # build segment by segment
python agent_mapper/session.py <id> view 33-36         # the map on the song's cells
python agent_mapper/session.py <id> check 33-36        # everything worth a second look, with addresses
python agent_mapper/session.py <id> missing            # figures most top maps share and yours hardly uses: run it once a draft is whole
python agent_mapper/session.py <id> pace               # the whole map on one page
python agent_mapper/session.py <id> returns            # bars that sound like an earlier bar, and whether the map answers (M86); maps by others too
python agent_mapper/surprises.py ExpertPlus 2                  # the bars that stand out most from their own map, in the top maps: where to look for a memorable move (M104)
python agent_mapper/critic.py whole OUT <id>          # a finished draft for one reader who looks for its weak places: every bar, pace, arm paths, the question (8 s). Do this before any blind pair
python agent_mapper/duel.py NAME <id>@112 <id> 33-41        # the usual way to ask a judge: the blind pair plus films of two simulated players, one command, about 40 s; a whole song works too (films are split every 16 bars, about 70 s); it also writes NAME_swap with the letters exchanged, for a second judge: only a version both choose has won
python agent_mapper/critic.py pair OUT <id>@112 <id> 33-41   # step 112 against now, as a blind pair for a fresh reader
python agent_mapper/session.py <id> stats | history | undo | preview 33
python agent_mapper/session.py <id> motion 33-36        # PNG: both sabers BETWEEN the notes, a still per eighth. Best single view for smoothness
$PY agent_mapper/playthrough.py play <map.zip> ExpertPlus --out DIR --player 0|1   # a simulated player plays it (needs Robo-Saber and its own Python, see the file), then: film DIR/p0.npz 33-36 --bpm B --phase P
python agent_mapper/session.py <id> sheet 33-38         # PNG: the player's view, one still per beat (review in 3D)
python agent_mapper/session.py <id> stage --palette synthwave --lights club --env BigMirrorEnvironment
python agent_mapper/session.py <id> export --install       # one difficulty as its own song folder
python agent_mapper/session.py mapset <id-Easy> <id-Hard> <id-Expert> … --install   # one song folder, every difficulty
python agent_mapper/page.py reply <request> "…" --status ready --session <id>
```
Ops (`session.py --help` for all): `note A H x,y CUT`, `del`, `cut`, `cell`, `move`, `bomb`, `wall`, `arc`,
`chain`, `copy a-b c [mirror]`, `restore a-b N` (bars as they stood after step N, for a rewrite that lost), `clear`, `mirror`, `light`, `unlight`, `boost`, `lights clear`, `lights copy`.
A = `bar.beat.sub`. A light `flash` or `on` holds until that group's next event; use `fade` for a light that dies.
Tools inform, never veto: facts (parity break, fast same-hand gap, note in a wall, cell clash) are reported
beside each step, and acting on them is the mapper's call.

## Needs
- DeFormer (12-stem separation) in its own checkout beside this repo (`../DeFormer`, or set
  `DEFORMER_HOME`) with its own venv and `checkpoints/deformer_m.pt`: see `agent_mapper/deformer_run.py`.
  Licence CC-BY-NC 4.0: free use only.
- A CUDA GPU for separation: it fits a 32 GB card with the slot-at-a-time decode (peak memory not measured) and takes about 1.2× the song's length on an RTX 5090. The CPU works, slowly.

## Train the ears (once per machine)
`hear.py` uses a small judge, `agent_mapper/ear_judge.npz`, that tells real sounds from wobble and bleed. It is not in the repository. It learns from made-up songs, never from anybody's music:
```
python agent_mapper/ear_truth.py && python agent_mapper/ear_truth.py wild 9 4                    # needs fluidsynth and a General MIDI sound font
$DEFORMER_HOME/.venv/bin/python -I agent_mapper/deformer_run.py outputs/ears/stems outputs/ears/truth/*.wav      # about 1.4 x their length
python agent_mapper/ear_train.py ; python agent_mapper/ear_score.py ; python agent_mapper/ear_score.py roles
```
