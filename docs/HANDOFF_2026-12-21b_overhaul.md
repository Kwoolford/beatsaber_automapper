> **RESUME HERE (2026-12-24, later).** The owner confirmed the readings of 0:24 and 0:45; at 1:49 the guitar leads and the voice is background. Bars 13-16 and 24-32 of Expert+ are retyped (steps 353-357) and installed as v4 TEST (0:00-1:16). The critic gave 6 and 7 before the last fixes; not scored since. **Wait for the owner's verdict** before bars 40-91. Known gaps: 24.4.3 left out on purpose (breath before the landing), bar 33 keeps the shape of the old runs, eight light flashes in these bars sit where a note used to be.

> **Earlier (2026-12-24, 19:25 EST).** The new ears exist: start with `hear.py SONG`, `hear.py SONG --plan`, `session.py ID hear a-b`. Results, weak spots and what is not done: top of [AUDIO_UPGRADE_PLAN.md](AUDIO_UPGRADE_PLAN.md). `focus` is retired. **No map was changed.**
> Next: (1) the owner reads the role map of SO TIRED and the words for 0:23-0:31 and 0:45-0:55; correct what he corrects. (2) Fill in the plan sheet, retype those two passages, he plays them. (3) The weak spots, then the not-done list.
> `hear` already names cuts that play nothing in the version he disliked: 13.2.3, 13.3.1, 15.2.1, 15.4.1, 26.1.3, 27.1.3, 27.2.1, 27.3.3, 28.2.3; 66 of 960 in the whole map.

> **Older note (2026-12-24, night EST). Backlog from the owner's review of v3 TEST (0:00-1:16). Nothing below is started. Fix the listening before mapping another bar.**
> **He agreed with this backlog and asked to go much further: the whole audio side gets rebuilt first. The plan is [AUDIO_UPGRADE_PLAN.md](AUDIO_UPGRADE_PLAN.md); start there. It replaces items 1-6 below, which were written around the guitar. His limit: "if we seriously need to hard code this much for guitar we should scrap this entire project". So: one description for every sound, drill-down at any depth, and a role map (who leads where) for the whole song before any note. Item 3 is mostly answered: the drums stay on the 123 BPM grid all song (spread 2-3 ms), so the changes are in the guitar's playing, not the tempo.**
>
> **His words:** "ok better but I can still tell you kind of have no idea whats going on with the actual guitar. much better though. Like the building up at 24 seconds its like the guitar is playing with the background, and its like a blob of notes that I cannot tell the reason. Like its simple up down guitar strumming and a simple background beat and theres a bunch of nonsense going on. The intro drop was much better though. Again at 45 seconds. You are literally throwing notes with no respect to the actual nuance of tempo and instruments. [...] There should be little tempo changes to match the tempo changes, actually giving throught to respective instruments. We are on the right track but I fear something is fundamentally wrong with how much feedback I need to give and we can't get this right."
>
> **Keep:** the intro drop (0:14-0:16) and the direction.
>
> **What is wrong underneath (measured after the review, bars 13-16 and 24-28):**
> - `focus` prints anything from 0.45 of a strong strike as "clear", and the mapper gave every mark an equal note. At 0:24 (bar 13) the guitar has four big strikes, 3.0, 3.2, 4.0 (2.5-3.0) and 1.0 (1.4), one medium, 3.3 (1.1), and a floor of 0.4-0.7 marks that may be ringing, bleed or ghost strums. Bar 13 has notes on that floor (2.1, 2.2, 2.3, 3.1). That is the blob.
>   Bars 14-15 are the same: about four and three strikes stand out, 10 and 8 note times were typed. M123's "every note of a run" was applied to a plain strum.
> - At 0:45-0:55 the strikes are nearer to equal (mostly 0.4-1.5), and many sit 30-60 ms off the 16th grid. Snapped to a grid and passed hand to hand, they became one even stream. Real pushes and rate changes, or detector noise? NOT KNOWN; the grid view cannot show it.
> - No view shows strum direction, which strike is accented, how long it rings, or where the guitar changes from slow to fast. The critic reads the same sheets, so it is blind to the same things: it gave bars 9-16 its best mark, 7.5.
>
> **Backlog, in order:**
> 1. **A guitar part view.** Free time, not a grid: each strike with its strength, ring length, offset and pitch, then the pattern in plain words (strum down-up, accents, where the rate changes). Weak marks are shown as weak, never as notes to play. Replace the 0.45 cut-off.
> 2. **Test the listening before trusting it.** On human top maps and Heavyweight: do the strikes this view calls important match where the human put notes, and do weak ones match where they put none? If not, fix the view, not the map.
> 3. **Check the tempo:** is 123 BPM constant, does the grid drift, are 0:24 and 0:45 straight 16ths, triplets or pushed?
> 4. **Write what each instrument plays, in words, for 0:23-0:31 and 0:45-0:55, and show the owner that text first.** A wrong reading costs him one line there instead of a playtest.
> 5. **Then retype only those two passages.** 0:24: down-up strumming in one arm, the simple beat in the other. 0:45: note spacing that follows the guitar's own rate, with space where it holds. Let him play them before anything else.
> 6. Give the critic the part in words and ask one question per note: which strike is this, and is it one a listener would notice?
> 7. Only after that: bars 40-91, then the other difficulties.

> **Older note (2026-12-24, evening EST), before his review of v3 TEST.** The owner reviewed Expert+ v2: "significantly better", but notes for their own sake, the lead guitar underplayed, no journey. Two things were done:
> 1. **The kit:** the advice to underplay is gone (M7 withdrawn, M61 rewritten, guide and skill turned round). The method is now: `focus` (what matters most in each section) -> `plan.md` -> tune to the user's wish -> type -> `ID focus` (which strikes of the leader are unplayed). New: `agent_mapper/focus.py`; `check` reports IMPOSSIBLE PAIR and cuts beside a wall. Rules M123-M127.
> 2. **0:00-1:16 (bars 1-39) retyped** by hand from a plan, steps 345-352, and installed as "SO TIRED ROCK v3 TEST (0:00-1:16)", which stops at bar 40. One critic gave the draft 6.5/10; its valid points are fixed, not scored again. **Nobody has played it. Wait for his verdict before mapping the rest this way.**
> Bars 41-91 of the session are still the old v2 (known fault: they underplay the guitar the same way). The other four difficulties are v2 as well.
> Known doubts: 26-32 already run full 16ths, so 33 may not feel like a lift; hands rarely cross the centre; 32 and 39 are the same bar.

> **Older note (2026-12-24, 13:15 EST).** Rules are at M122; read M95-M122 first, and run `session.py ID missing` on every whole draft. Nothing is installed or shown to the owner, no question is waiting on him, nobody has played any of it.
> Steps: Expert+ 344, Expert 155, Hard 126, Normal 48, Easy 29. Blind tests 33-38 against human maps: 10 of 12 votes; since test 10: 31 of 45 (36 and 38 met an Expert map). The readers judge on paper and like the busier or more varied map; read M105 and the end of `docs/blind/133b.md` before believing a win.
> What worked today: one arm riffs, one stomps (M102); stop where the riff stops (M107); play the lead when the drums drop out (M108); a last chorus with a new answer (M109); one arm holds the voice in a slow song (M106). What lost: plain scissors, a hang over a running guitar, true opposites only, my run in 49.
> A whole-song pair cannot pick a winner (six readers, six times "B"; `CRITIC.md`): judge passages, read whole songs only for weak spots. The method that worked: do not invent a figure for a flat bar; ask where the present one should land (M111), travel (M110, M112) or which arm has no job (M113).
> Next: (1) M107-M113 in Normal and Easy where they fit (75-76 and 80-81 have the hang, not judged). (2) Expert+ 42-45 and 48-55 are one rhythm for twelve bars; 81-82 may be cramped (one reader; others liked it); 10/14/74 and 11/15/79 are copies. (3) Lights for the bars changed on this day. (4) No unopened human song is left: new blind tests need new top maps.

> **Older note (2026-12-24, early EST).** Read M84-M96 (M90-M96 are the showpieces: sweep-hang-slam, walking run, arcs in loud bars, both arms rolling, hold and pick; M97 is the run that breathes). The night's finding: when the music comes back, the map comes back (M86), as long as the same instrument leads (M87); end every fourth bar (M88). `session.py ID returns` lists the chances and names both leaders.
> Judges: a lone "slight" says nothing (`CRITIC.md`, last entry). `duel.py` writes both letter orders; only a version both readers choose has won. Nothing is installed or shown to the owner; no question is waiting on him.
> Next: (1) Expert+ 66-68 and 25-28 are done and confirmed with both letter orders (M89); do the same for 42-48, and for 25-32 in Expert and Hard. (2) The edits typed after each verdict are not judged. (3) Blind test 31 at a density close to the human's; test 30 was won with 74 cuts against 45 and proves little. (4) Lights and walls have not been checked against the notes changed tonight, beyond stray flashes.

> **RESUME HERE (2026-12-23, late evening EST).** The reference is now **Heavyweight** (built into the game; `official.py heavyweight`, any difficulty through `study.py heavyweight BARS --diff D`). Read M71-M74 first. Pass the riff between the arms, stack the snare, keep doubles rare.
> Work list: the last "Next" line of `TOOLKIT_LOG.md`. The owner is away a day or two and will look later: nothing is installed. No question is waiting on him.

> **RESUME HERE (2026-12-23, 16:55 EST).** Judge by feel, not by counts (`CRITIC.md`, "Judge by feel"); watch every edit with `playthrough.py`, both players. Rules are at M70. The critic's mark is not a gate: it gave our Expert+ and a loved human map the same 6/10.
> Use it for where, why, and old against new. Work list: the last "Next" line of `TOOLKIT_LOG.md` (66-70, 74-76, 79-83 as sentences, with sideways travel; 85-87 winding up; a riff break every fourth bar), then the other four difficulties. Nothing is installed in the game or shown to Kyle.

> **Older note (2026-12-23, 16:10 EST).** Nothing is installed or shown to Kyle; not at 9.5 (about 7.5 for Expert+, lower for the rest). Rules are at M67. Start with `docs/MAPPING_GUIDE.md`.
> 1. **Judge the whole Expert+ again** (pair, with pace sheets): 48-51 are new (stacks, won "clear"), and 26, 28, 53-54, 83 and the walls have not been judged. Then lighten 67 and 71, and raise 82.
> 2. **Use stacks where one arm already leads** in Expert and Hard; half their cuts sit in doubles (.51, top maps' p90 is about .45). Leave 77-78 alone, the sweep is an idea. `outputs/tools/census.py` lists every device against ours.
> 3. Blind test 30 with stacks in the vocabulary from the first note. The tally is 17 of 29 votes since test 10, after four corrections (`CRITIC.md`, "Correction").
> 4. Walls are in Expert+, Expert and Hard at a few moments; nobody has seen them in the game. Normal and Easy have none.
> 5. Robo-Saber still needs Kyle's yes. No other model has tried the guide (that needs his OK too).

> **Older note (2026-12-22, late evening EST, paced session).** Nothing is installed or shown to Kyle; not at 9.5.
> Done since: Expert intro, Easy 17-24/42-56 (see the log). Next:
> 1. Left from the four-difficulty pacing read: Expert thin 62-64 and 46-49, raise 74-76; Hard thin bar 12 (12 swings, its busiest) and maybe 77-78; Normal thin 62-64, raise 74-76; Easy thin 17-20 and 57-59, raise 75. The climax 81-84 is done in all.
> 2. Expert+ 42-56 is still level (11.5): shape it. Judge 81, 38 and 62-63 as they are now. 3. Widen the cuts in use (11 against a median of 17).
> 4. Re-ask old density verdicts that lost, with the pace sheets (53-54, 60-64). 5. Blind test 20.
> 6. Robo-Saber needs Kyle's yes. Blind tests 10-19: 11 of 20 votes against human maps. Judge validity 9 of 11.

# HANDOFF 2026-12-21 (b): toolkit overhaul. Resume here.

> **RESUME HERE (2026-12-22).** Step 0 is done (Robo-Saber not run). Step 1: three of the blind tests are done, continue with 2144 and 28240 (audio already analysed; some of
> their bars were seen only by the critic, not by the mapper). Step 2's views exist. Step 3's critic exists, with limits (`docs/CRITIC.md`). Step 4: session `SO_TIRED-v2-ExpertPlus`
> has bars 1-56 (no lights). Read `docs/MAPPING_GUIDE.md` first. Next: bar 57 on, then lights. The critic's advice still open: bars 5-7 should follow the guitar's own rhythm; bar 9's landing needs a bigger gesture.
> Details: `docs/TOOLKIT_LOG.md`, last two entries. Correction to the text below: bs-parity's arm-rotation support is only planned.

**Where things stand (all times EST, 2026-12-21 evening).** SO TIRED ROCK has five hand-typed difficulties, installed as one BSManager folder via `session.py mapset`. Kyle reviewed the Expert+ intro and **rated it 1.5/10**. He will not look at another map until the toolkit is overhauled **and** the agent can honestly claim **9.5/10 confidence** in a map's quality. The existing SO TIRED maps are the **before** set: keep them, do not polish them.

## What Kyle found (Expert+, bars 1-8), in his words where possible
- "At surface level following the beat, but is not transitioning between instruments, or even acknowledging … the epic guitar shred from 13-15. There's no notes here." Bar 8: the guitar is at -1 dB (the loudest in the song) and the run is labelled `sfx`. The drums drop, so energy read 3/9, and the agent treated it as a breath. The same mistake is in every difficulty.
- The intro diagonals "aren't opposite of a swing so it's not smooth." They were added to hit the human diagonal share, not for the music.
- The intro "1, 2, 3, 4 on repeat guitar building up" was not played. "The best mappers in the world would have a single arm play this rising crescendo with the dominant lead hand and play supplemental notes with the alternative."
- "It's like the notes have no intent behind them." "Every note needs attention to detail if we want to be the best."
- **Still frames DO show smoothness.** "Arms do not move in many directions." The agent was wrong to say otherwise: the swing path from one note to the next is readable from consecutive frames (position + cut direction).
- "I do not find any of the feedback I am giving you is eye opening … you could have easily found this if you critiqued your work good enough."

## The work, in order
### 0. First: try existing swing and playthrough simulators (Kyle's hunch, 2026-12-21)
Seeing where the hands are between notes should not start from scratch. Evaluate these first (licence, whether code and weights are public, whether they run locally on our map zips), and check the local capability catalog before installing anything new:
- **Robo-Saber**: simulated VR players that play a map, learned from real play recordings (BOXRR-23). Paper https://arxiv.org/html/2602.18319v1, preprint https://users.aalto.fi/~kimn1/robo-saber/paper/robo-saber-preprint.pdf. If usable: render its hand and arm paths for the human study maps and ours, side by side.
- **BeatLeader analyzer**: the library behind BeatLeader's pass and tech ratings; per-swing simulation data (angles, path). https://context7.com/beatleader/beatleader-analyzer. Likely the best smoothness measure: calibrated on real ranked maps.
- **bs-parity** (https://github.com/GalaxyMaster2/bs-parity): parity with arm rotation. **bsmap parity module** (https://jsr.io/@kvl/bsmap/doc/extensions/parity/).

Whatever works feeds the smoothness view in step 2 and the critique agent in step 3. Nothing has been installed or tested yet.

### 1. Blind test: learn what smooth and musical means, from the best maps
`data/topmaps/` has 40 top-rated maps, **all with audio** (list: `ls data/topmaps`). For each study song:
1. **Seal first.** Without opening the human map's notes, map a section (or the whole song, Expert/Expert+) by hand. Write down **every reason and assumption** per note or phrase: which sound it plays, why this hand, why this cell and cut, and where the arm comes from and goes. Commit it before looking (the hash proves it was blind).
2. **Then compare** with the human map, phrase by phrase: how they handled each instrument (lead guitar, vocals, drums, drops, shreds, builds, breaths), which hand leads, how they angle, how the arm travels, where they break pattern, and what they leave unmapped.
3. **Write rules** from the differences in `docs/MAPPING_RULES.md`. Each rule needs a human example (song, bar) and a counter-example. Keep rules about **smoothness** (arm path, wrist roll, reversals, travel distance) separate from rules about **musicality** (instrument → hand, lead line → height, showcase moments).
4. Repeat across genres and tempos until the rules stop changing. Suggested first set, nearest to SO TIRED: The Phoenix (138), Fallen Kingdom 1f8d6 (138), Legends Never Die (140), Shut Up and Dance (128, Normal→Expert+, useful for the lower difficulties), Bad Things (184), We Won't Be Alone (175). Then the review songset (1f767, 1f913, 1f333) for variety.
   Caveat: the agent has seen corpus-wide statistics before, but not these maps' bar-by-bar placement. Do not open a study map's notes before its blind map is committed.

### 2. Overhaul the toolkit (driven by what the blind test teaches; at least these)
- **Every note names its sound.** An op field such as `for e.gtr A5` / `kick` / `vocal "you"`. The view shows it, and a note with no reason is flagged.
- **Unmapped-prominent view.** Per bar, the loudest onsets, melody peaks and runs that carry no note. A drum drop under a loud instrument must never read as low energy. A dense `sfx` run is checked against the guitar (the instrument separation misfiles guitar).
- **Lead line vs lead hand.** A per-section lead instrument; its pitch contour is drawn beside the lead hand's note heights.
- **Smoothness from geometry.** Per hand: the wrist-roll angle between consecutive cuts (180° = clean reversal, 135° = a mild angle, 90° or less = a twist), the travel distance, and the arm's entry and exit direction. Also a still-frame strip that draws each arm's path. The thresholds come from the human maps in step 1, not from guesses.
- **Retire stat-chasing.** Diagonal share, NPS and row mix become descriptions shown after the fact, never targets.

### 3. A separate critique agent (Kyle asked for this)
At every overhaul checkpoint, start a **separate** critique agent (via the Agent tool; a fresh agent with no access to the mapper's reasons). It rates the map from the song score, the map listing, the 3D sheets and `docs/MAPPING_RULES.md`. The output is a score out of 10 per section and per criterion (intent per note, instrument interplay, lead hand, smoothness, showcase moments, variety, readability, lights), with the worst bars named.
- **Calibrate it first:** it must rate the SO TIRED Expert+ intro around Kyle's 1.5/10, and the human study maps high. If it doesn't, fix the rubric before trusting it.
- The mapper may not argue scores down. It either fixes the bars or records why not.

### 4. Only then: remap SO TIRED ROCK
Start with Expert+ (bar 8 shred first, then the intro build with a lead hand), then the other difficulties. Show Kyle a map only when the critique agent **and** the agent's own bar-by-bar read both reach 9.5/10, with the evidence in `docs/TOOLKIT_LOG.md`.

## Ground rules (still in force)
Map by hand (no generator writes notes). Lower difficulties are written from the song. Name every shortcut. "Reviewed" means bars read against the instruments; say exactly which check was run (a grep for error symbols is not a review). Commit and push the work (public repo, the usual precautions). No test cases or gates. Kyle sees milestones only.

## Files
- Before-set sessions: `outputs/sessions/SO_TIRED_ROCK_-_NUEKI-{Easy,Normal,Hard,Expert,ExpertPlus}`; mapset `outputs/sessions/SO_TIRED_ROCK_-_NUEKI-Mapset.zip`.
- Log with the correction: `docs/TOOLKIT_LOG.md` (last entry). Toolkit commands: `docs/TOOLKIT.md`.
- Scratch tools copied to `outputs/tools/` (git-ignored, local only): `scan.py map.zip` (flow scan), `ls.py map.zip a-b` (per-bar note listing), `profile2.py Diff zips…` (shape vs humans), `lightops.py` (a map's lights as ops). Fold the useful parts into `agent_mapper/` during the overhaul.

## Open list from the last whole-map read of Expert+ (2026-12-24, packet `weakP2`, nothing applied yet)
- **74, 79:** copies of 10 and 11 under a busier guitar; the last chorus should grow. Try small 16th answers (74: R 3.1 21↑, 3.2 20↓; 79: L 3.1 11↑, 3.2 10↓).
- **30:** exact copy of 26, left arm idle from beat 3 (L 3.2 01↖, 4.2 10↓). **54:** thin after 53. **60:** one double under full drums. **18:** one left cut in the bar.
- **Tangles to look at:** 37.4 and 81.4 (left dives into the lane of the right's stack), 84.3.2-4.0 (two-row jump after 16ths), walls beside 72.3-4.0.
- 82.3 is the braid that won under both letters: keep it.
- Not judged since their last edit: Expert 28, 55 (wind-up lane), Hard 55, Easy 60, the lists of single bars in the log.
