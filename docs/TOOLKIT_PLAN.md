# The interactive map toolkit (plan, 2026-12-21, rewritten the same day on Kyle's word)

**What we are building:** an interactive way for an AI agent to build a Beat Saber map, with a user talking to it. The agent is the
mapper. The toolkit gives it **ears** (every instrument's notes in the song), **eyes** (the map beside the song, and a preview),
**hands** (place and edit notes, walls, arcs, chains by bar and beat), a **stage** (colours, lights, effects) and a **page** the user
works in. Background: `docs/audit_2026-12-21_ml_pipeline_and_toolkit.md`.

## Kyle's words this plan answers to
- *"We are building an interactive way for you to build a map. If you need to rely on test cases I will wait for the next
  generation of models."*
- *"There's a lot of novel and unique ways to map and I'm not an expert. I do not want to handicap creativity."*
- *"No reason for me to intervene unless it's a massive version milestone."*
- The product, in his words: *"this song, this difficulty (estimated NPS), this color palette, misc notes (challenge map, only map
  drums) then a feedback loop after first pass."* The agent *"builds decorations and colors and effects based on a few presets that
  it can then run with."*
- From the charter (TODO.md, immutable): plan a vision first, read the song as a listener, design the flow, build segment by
  segment, note by note.

## Principles
1. **Creativity first.** Tools inform; they never veto or score. No quality gates, test suites, corruption benches or "SHIP?" pages
   in this work. Facts the agent may want (a swing that breaks parity, two notes in one spot, a wall over a note, notes per second)
   are shown as facts it can choose to act on. A deliberately unusual map is allowed.
2. **The agent does the mapping, by hand, with tools.** `autobuild` may be a starting sketch if the agent chooses; it is never the
   deliverable. No ML retrain in this plan.
3. **No knobs.** A deliverable is a capability the agent or the user gains, never a flag or threshold.
4. **Done = used.** A version is done when the agent has built a real map with it on a song it has never seen and written down
   what it could and couldn't do or perceive. Each "couldn't" is the next piece of work.
5. **Kyle sees version milestones only.** Nothing is sent to him in between, no questions, no maps.
6. **No generator scripts, and you review your own work (Kyle, 2026-12-21).** A Python script that writes the map is not mapping,
   whatever tools it calls. Place and edit the notes yourself, section by section, through the session tools, deciding each one
   from what the song does there. Before calling any map ready, go through every bar yourself in the score view and the preview,
   fix what you find, and write down what you looked at and changed. "No gates" means no automated pass/fail; it never means
   skipping your own review. You are the reviewer: Kyle is not.

## Versions

**v0.1 Ears: the song score.** DeFormer separates each song into 12 stems (drums, bass, vocals, piano, acoustic guitar, electric
guitar, wind, pitched percussion, keys, sitar, sfx, strings). Each stem becomes notes: pitched stems by transcription
(basic-pitch is installed), drums as kick / snare / hat / cymbal, vocals with pitch and lyric syllables (whisper, already cached for
some songs). Plus beats, downbeats, bars, sections with which ones repeat, and energy. One compact cached file per song, readable as
text (any bar range: what each instrument does) and as arrays. Done when the agent can open any bar of a new song and say what
every instrument is doing there, and the user can hear each stem.

**v0.2 Eyes and hands: building a map in a session.** A map session per song and difficulty: place, move, delete and transform
notes / walls / arcs / chains by bar and beat (existing `mapedit.py`), with undo and a history of what changed and why. Views: the
map beside the song score at the same timestamps (existing `score.py`), a flow view of both hands, and a 3D preview in the browser
from any bar. All of it exposed as tools any agent harness can call (an MCP server plus CLI). Done when the agent builds a full map
on a new song by its own plan, segment by segment.

**v0.3 Stage: colours, lights and effects.** Colour palettes (presets and custom left / right / lights / walls), light-show
presets (for example calm, club, concert, strobe-free) driven by the song score (sections, drops, drum hits, vocals), environment
choice, and the agent free to go beyond any preset. Existing start: `src/beatsaber_automapper/generation/lighting_rules.py`.

**v0.4 The page.** A local web page: drop a song; see suggestions (each difficulty with an estimated NPS from the
song score, and what would make it hard: speed, density or swing angle); pick difficulty / NPS, palette, light preset, and free notes
("challenge map", "only map drums", "follow the vocals in the chorus"). The agent writes its plan (shown), builds the first pass,
the user previews it, marks a bar range and says what to change, the agent edits, repeat. Export a zip and install it into the
game's custom levels.

**v1 = the milestone Kyle sees:** the whole loop, on songs of his choice.

## Not in this plan
Retraining the ML model; decode or autobuild tuning; automated judges of quality; any message or map to Kyle before v1.
