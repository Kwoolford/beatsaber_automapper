---
name: map
description: Read or audit a Beat Saber map as text, with the song's instruments beside the notes. Use when the user says /map, "show me that map", "read bars N-M", "why does this section feel wrong", "compare these two maps", or asks what the ML pipeline produced. To make a map or change one, use buildmap.
---

# /map: read a map against its song

Works on any map: a session, a zip, an installed map's folder, or the id of a top map. Work from the repository this file lives in
(`dirname "$(readlink -f SKILL.md)"`, two levels up), with `.venv/bin/python`. Quote folder names that have spaces.

| To see | Command |
|---|---|
| the whole map, one line per bar, beside the song's energy | `agent_mapper/session.py MAP.zip pace` |
| notes under the instruments | `agent_mapper/session.py MAP.zip view 33-36 --diff Expert` |
| what each note plays, and loud sounds with no note | `agent_mapper/session.py MAP.zip intent 33-36` |
| every question the toolkit can ask, on one page | `agent_mapper/session.py MAP.zip check 33-40` |
| where both sabers travel between the notes, as stills | `agent_mapper/session.py MAP.zip motion 33-36` |
| each arm's path as a picture | `agent_mapper/session.py MAP.zip arms 33-40` |
| who plays what; riffs that return; hurried reaches | `hands`, `figures`, `travel` |
| variety next to top maps | `shape 33-40`, `texture`, `rhythm` |
| a top map by its id | `agent_mapper/study.py 32693 35-42` |
| its lights | `agent_mapper/lightview.py` |

Without `--diff` the hardest difficulty is read. A song seen for the first time is scored first: a few minutes and about 20 GB of GPU memory.
**Do not open the human map of a song you may still use for a blind test** (`docs/CRITIC.md`).

## How to answer "why does this feel wrong?"
1. `pace`: does the map rise and fall with the song? Then read the bars in question in `view`.
2. Bar by bar, say what a listener hears first, and whether a hand plays it. Then follow each arm: where does it come from, where must it go next?
3. Only now `check` and `intent`. They ask questions; a clean page is not a verdict. The first map made here was clean and its player gave the intro 1.5 out of 10.
4. Answer with addresses: what the music does at 33.2.0, what the notes do, what you would do instead.

To compare two versions, read both yourself first, then see "Judging" in the buildmap skill.

## Limits
Nobody here hears the song or feels the swing. Sounds come from separated stems; pitches in fast runs are rough. The player is the judge of feel.
The older `scripts/map_view.py` and the cohort scorecard belong to the ML pipeline; use them only for that work.
