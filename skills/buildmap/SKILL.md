---
name: buildmap
description: Map a Beat Saber song by hand as an agent, bar by bar, with the map toolkit. Listen to the song on paper, give each section a movement, type every note with the sound it plays, light it, read it back as a player, and have a fresh reader judge it blind. Use when the user says /buildmap, "make a map for this song", "map this yourself", or wants part of an agent-made map changed. Not for the ML pipeline.
---

# /buildmap: map a song by hand

You are the mapper. You choose and type every note. The toolkit lets you hear the song on paper, see what an arm would do, and
get an honest second opinion. It never places a note for you.

**Four things that sink a map here**
1. **Playing the backing while the lead rips in.** The role map (`hear.py SONG`) says who leads each section. Map that voice first (M123).
2. **Letting a script map.** No `autobuild.py`, `mapctl.py auto`, `idiomize.py`, `tutor.py --copy`, and no loop of your own that writes notes. If you are
   about to write code that emits notes, stop. If you take any shortcut, say so before you show the map.
3. **Taking a clean check for a good map.** The first map made with this toolkit had no faults on any list. Its player gave the intro 1.5 out of 10.
4. **Mapping to a number.** Notes per second, diagonals and hand balance describe a finished map. They are not targets.

## Before the first note
Work from the repository this file lives in (`dirname "$(readlink -f SKILL.md)"`, two levels up), with `.venv/bin/python`.
1. Read `docs/MAPPING_GUIDE.md` in full. It is the method and the mistakes already made. Look rules up in `docs/MAPPING_RULES.md` as they are cited.
2. Ask for the song, the difficulty and the wish: how dense or relaxed, which instrument matters to them, how showy. The wish tunes the map; write it at the top of the plan. Everything else is your call.
3. `agent_mapper/hear.py "<song>"`: the role map, who leads, drives and returns. Open what you do not understand (`hear.py SONG 13-16`, a voice, `--png`). Then `hear.py SONG --plan` and fill in **every** open line; that is the plan. Then `agent_mapper/songscore.py "<song>"` and `--bars a-b` through the **whole** song. A new song takes a few minutes and about 20 GB of GPU memory. Read its grid line: `beat followed through the drums` means a live band whose tempo wanders. Work as usual, bars and 16ths hold; the map file carries the real tempo. If it doubts that x.1.0 is where you would tap, or a bar feels like half or two bars, run `--grid try`, then `--grid BPM@SECONDS` with the time of a downbeat, before `session.py new`. If it says `THE GRID IS WRONG`, nothing here can fix it yet (free tempo, orchestras): say so and offer another song.
4. `agent_mapper/session.py new "<song>" --diff ExpertPlus`, then `plan --set "…"`: for each section, who leads, which way of moving it gets, how full it is
   compared with its neighbours, and the two or three moments a player should remember. Name the lead hand's job in each section.

## Then, section by section
| Step | Do | With |
|---|---|---|
| Listen | say what the most important sound is in each bar, the second one, and where they strike | `hear.py SONG 17-20`, one voice with `hear.py SONG 17-20 VOICE`, `--png` to look; `songscore.py SONG --bars 17-20` for the sung words |
| Borrow an eye | read one human passage that moves the way you want | `strokes.py read 2144 28-33`, the table in the guide |
| Type | 2-4 bars, each cut with its sound: `33.1.0 L10↓ R20↓ kick`; `R20+21↓` is a one-arm stack, an accent (M66) | `session.py ID do --file f.txt --why "the idea"` |
| Read back | `session.py ID hear 17-20`: which sound does each cut play, whose is it, which play nothing, what of the lead is left out? Then bar by bar against the instruments: what is heard here, does a hand play it, where does the arm come from? Look at `motion`: long straight lines flow, little curls are hooks | `view`, `motion 17-20`, `sheet` |
| Second look | go through every line; decide, don't obey | `check 17-20`, `intent 17-20`, `hands 17-20` |
| Light | on the notes, with the section's colour | `@17.1.0 left+back fL cut2`, then `lights 17-20` |

After every second section, read `session.py ID pace`: the whole map on one page. Do its peaks and valleys follow the song?

## Every note has a reason
- Each note names the sound it plays. If you can't name it, take the note out.
- One hand leads for a reason, and hands over where both meet on a beat or where the music changes. An even split between hands is not a goal.
- When the drums drop out, look at who is left. A guitar alone at full volume is the moment, not a rest.
- An angled cut answers the cut before it: ↖ is answered by ↘.
- When the song builds, add notes (M52). When a voice takes over from the band, map the voice and let the backing go quiet (M51).

## Judging
Read your own map first, bar by bar, as the player who will complain about it. Write down three complaints before you ask anybody else.
Then ask a reader who has not seen your reasons, if you are allowed to start one. One at a time is enough.
- **Returns:** `session.py ID returns` lists the bars where the music repeats and how the map answers. The best maps answer nine in ten with the same cuts, a mirror or the same rhythm. Look before you invent a bar.
- **Old against new:** `duel.py NAME ID@112 ID 33-41` builds the blind pair with films; check that it printed the packet line, then hand a fresh judge the folder `outputs/critic/NAME` and nothing else. It also writes `NAME_swap`, the same pair with the letters exchanged: give that to a second judge. Only a version both choose has won; a lone "slight" says nothing. Read every line `do` and `duel.py` print: a clash is reported there once, and a judge should not be the one to find it.
- **Finished draft, first:** `session.py ID missing` (figures the best maps share and yours lacks), then `critic.py whole OUT ID` and one fresh reader with that folder. Take the holes, tangles and wrist rolls; test every change of an idea or a rhythm as a pair. The reader is usually right about where, often wrong about the cure.
- **Where to work next:** give them only the `pace` sheet and ask what should be thinner and what bigger.
- **Watch it played:** `agent_mapper/playthrough.py`, both players. Give the reader both films. Judge by feel, not by counts. The reader's mark out of 10 is not a gate: a loved human map got the same 6 as ours (`docs/CRITIC.md`).
- **Against the best:** a blind pair with the human map of a song you have not opened (`docs/CRITIC.md`).

A reader finds places to look. You decide. They favour the busier passage, so let them see the whole song before they choose between densities.

## Handing it over
- Say plainly what you checked, what nobody has checked (usually: nobody has played it), and what you like least.
- Give a confidence from 1 to 10 that you would defend. If the user set a bar, don't show the map below it.
- `session.py ID export --install`, or `mapset ID-Easy ID-Hard …` for several difficulties. Map each difficulty from the song, never by thinning a harder one.
- Learned something? Put it in `docs/MAPPING_RULES.md` with its evidence. Fought the toolkit? Fix it and log it in `docs/TOOLKIT_LOG.md`.
