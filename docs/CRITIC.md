# The critique agent

A separate agent rates passages without seeing who made them or why. Build the packets with `agent_mapper/critic.py`, start a **fresh** agent each round
with the brief below, and never show it the key, the mapping log or an expected score. Mix human passages in every time, so each round checks the critic too.

## Brief (standards every passage is held to)
Scale: 10 = as good as the best mappers in the world, 5 = playable but ordinary, 1 = fails the song. Use the whole scale.

1. **Showcase moments are the test.** Find the moment a listener would remember (a solo, a drop, a landing, a build). If the lead instrument plays a showcase and
   the map leaves it largely unplayed, the passage fails the song: 3 or lower, however tidy the rest is. Silence is only "restraint" when the music is quiet too,
   or when one clear gesture carries the moment.
2. **Intent.** You should be able to say what each hand plays and why. A generic beat under a leading melody has no intent, even when it is on time.
3. **A build must build.** If the lead line rises or grows over several bars, the notes should grow, climb or gather with it.
4. **Smooth means the next cut reverses the last.** For reference, human Expert+ maps average 18-30 degrees of roll with 3-17 % of swings over 50. A passage averaging
   over 40 on plain, steady notes zigzags. Rolls inside arcs or after a pause are normal.
5. **Smooth is not enough.** The same two strokes over and over is dull. Look for width, crossing, contrast and ideas that return.
6. More notes are not better, fewer are not better.

## Calibration log
**Round 1, 2026-12-22 (without points 1, 3 and the roll reference): not calibrated.** Human passages 8.6, 8.2, 7.8, 5.7. My blind maps 6.3, 5.2, 2.9.
The old SO TIRED Expert+ intro got **6.6; Kyle rated it 1.5**. The critic saw the unplayed shred and excused it as a dramatic stop.

**Round 2, 2026-12-22 (brief as above, fresh agent, eight passages, seven of them new).** Human: 7.1 (1f913), 6.7 (1f333), 6.6 (2144), 5.9 (1f8d6), 5.1 (1f767 Expert).
Ours (old set): 5.3 (Expert 25-32), 4.6 (Expert+ 65-72), **2.5 (Expert+ intro; Kyle 1.5)**. The order now agrees with Kyle, and four of five human passages beat everything of ours.
*Limits:* the brief was written from Kyle's remarks on that same intro, so his 1.5 is not an independent test. One human passage fell below one of ours.
**The critic's ceiling is about 7-8.6 even for top human maps, so "9.5" cannot be read off its scale.** Read our score against the human passages in the same round.

**Round 3 (new SO TIRED bars 1-16, first try).** human 1f913 ExpertPlus 41-48 **7.9**; ours SO_TIRED-v2-ExpertPlus ExpertPlus 1-8 **7.7**; human 1f333 ExpertPlus 9-16 **7.3**; human 2144 ExpertPlus 8-15 **6.4**; ours SO_TIRED_ROCK_-_NUEKI-ExpertPlus ExpertPlus 9-16 **5.5**; ours SO_TIRED-v2-ExpertPlus ExpertPlus 9-16 **4.9**; human 28240 ExpertPlus 17-24 **3.0**.
**Round 4 (bars 8-16 remapped around the guitar riff).** ours SO_TIRED-v2-ExpertPlus ExpertPlus 1-8 **8.2**; human 28240 ExpertPlus 49-56 **6.8**; ours SO_TIRED-v2-ExpertPlus ExpertPlus 9-16 **6.3**; human 1f913 ExpertPlus 57-64 **5.8**; human 1f333 ExpertPlus 49-56 **5.3**; human 32693 ExpertPlus 100-107 **4.7**; human 2144 ExpertPlus 60-67 **3.0**.

**Round 5 (new SO TIRED bars 17-24).** Ours new **7.7**; human 1f913 25-32 **7.5**; human 28240 65-72 **6.6**; human 1f333 65-72 **6.4**; human 66e6 58-65 **6.2**; ours old **2.7**.

**Correction, 2026-12-22.** In rounds 3, 4 and 5 (and any earlier round that used it) the 28240 passages showed the wrong bars: that map counts at twice the score's tempo and the view did not
convert. Its scores (3.0, 6.8, 6.6) are void. The other songs run at the score's tempo and were not affected. Fixed in `study.py`.

**Round 6 (new SO TIRED bars 25-41; corrected human view).** Ours new 33-41 **7.9**; human 28240 43-50 **7.2**; ours new 25-32 **6.4**; human 2144 89-96 **6.0**; ours new 9-16 **5.0**
(6.3 in round 4); human 1f913 13-20 **3.2**; ours old 25-32 **2.4**. The same bars moving 1.3 between rounds is the size of the noise. After the round, 31 and 33-34 were rewritten on its advice and have not been re-scored.

**Round 7 (9-16 rebuilt, 42-56 new).** Ours new 49-56 **7.6**, 29-36 **7.3**; human 32693 60-67 **7.0**; human 28240 61-68 **6.8**; ours new 9-16 **6.4**, 42-49 **6.1**; human 66e6 70-77 **4.0**;
ours old 49-56 **2.4**. Bars 9, 13, 15 and 48 were edited on its advice afterwards and have not been re-scored.

**Round 8 (57-88 new).** Ours new 65-72 **6.6**; human 2144 101-108 **6.1**; ours old 65-72 **5.7**; ours new 73-80 **5.5**; human 1f913 65-72 **5.5**; ours new 81-88 **5.3**; human 32693 84-91 **5.0**;
ours new 57-64 **4.6**. Useful: bar 88 (guitar alone at full level, scattered notes), 86, the vocal rhythm in 59, plain doubles in 74 and 82. All rewritten afterwards, not re-scored. Its complaints about the pauses at 64.4
and 80.4 were not followed: they are the breath before a landing (M10).

**Round 9.** Ours new 81-88 **7.4** (5.3 in round 8); human 28240 73-80 **6.9**; human 1f333 97-104 **6.6**; ours 17-24 **6.2**, 42-49 **5.9**, 57-64 **5.7**, 9-16 **5.2**; human 66e6 86-93 **3.8**.
Bars 9-16 had now been low in four rounds, so they were rebuilt. "The good ideas mostly appear once and are not developed" led to rule M21.

**Round 10.** Ours 73-80 **7.4**, 9-16 rebuilt **7.3**, 42-49 **7.1**; human 2144 77-84 / 1f913 81-88 / 32693 52-59 **4.0-6.8**; ours 25-32 **6.5**, 57-64 **6.1**. Bars 13-16, 29-32, 46, 60, 63, 67-70 and 75 were rewritten
afterwards so that rhythms return, and have not been re-scored.

**Round 11.** Human 28240 85-92 **7.6**; ours 65-72 **7.0**, 25-32 **6.8**, 13-20 **6.7**, 1-8 **6.4**; human 1f913 89-96 **5.6**; ours 57-64 **5.4**; human 1f333 73-80 **5.1**. Three complaints held up against the
score and were fixed: 5-7 did not grow into the shred, beat 3 was skipped in 26 and 30, and the guitar's A5 in 68 had no note.

**Round 12, lower difficulties, each judged as its own.** Ours Expert 65-72 **7.2**; human 32693 Expert **6.5**; ours Hard 9-16 **6.0**, Hard 42-49 **5.7**, Expert 17-24 **5.4**, Normal 25-32 **5.3**; human 2144 Hard **4.4**,
2144 Normal **3.2**. The useful finding: the voice in 17-20 enters off the beat and the notes sat on it.

**Round 13, mixed difficulties.** Ours Expert+ 84-91 **8.2** (top); human 28240 41-48 **7.8**; ours Expert+ 17-24 **7.6** (6.2 in round 9), 57-64 **6.7** (5.4 in round 11), Expert 17-24 **6.6** (5.4 in round 12), Hard 57-64 **6.0**,
Easy 9-16 **6.0**; human 32693 Easy **3.8**. Four specific complaints were checked against the score and fixed afterwards.

**Round 14, two critics in parallel, every Expert+ section.** Ours: 65-72 **7.6**, 33-40 **7.4**, 73-80 **7.4**, 25-32 **7.1**, 1-8 **7.0**, 49-56 **6.7**, 41-48 **6.6**, 9-16 **6.5**, 17-24 **6.4**, 57-64 **6.0**. Human: 2144 **6.2**, 32693 **5.4**,
1f333 **5.3**, 1f913 **4.6**, 66e6 **3.4**, 28240 **2.8** (its guitar solo, which the human left unmapped).

**The critic is now used up as a ranking.** Ten of ours above six passages from maps people love cannot be quality; it is a brief that rewards what we write. The maps were edited against its reports for fourteen rounds. Its single
complaints are still worth checking against the score. Its numbers are not evidence any more. Next test: hide one of ours among human passages and ask which one a machine wrote, and why.

**Spot the machine, first run (three readers, six passages each, one of ours in each).** Ours got 70 % (first of six; correct), 48 % (second, behind a human 1f913 at 62 %) and 18 % (fourth of six). One packet held an empty human passage (28240 97-104), so it was really five.
Two readers independently gave the same tell: the rhythm returns but the cells are reshuffled. That one was then measured and held up (M26). This question gives more useful complaints than a score. Three readers is a small sample.

**Second run, after the figure pass (three new readers, new human passages).** Ours got 50 % (first of six), 14 % (fourth) and 78 % (first). Over both runs the reader's top pick was ours in 3 of 6 packets; guessing gives 1 of 6. The human 32693 100-107 got 88 %, and 28240 33-40 got 77 %.
**The readers contradict each other:** in run one the tell was reshuffled cells, in run two exact copies and an exact mirror. So a reader's tell is a hypothesis; measure it on the top maps before editing. Two were measured: figures (M26) held up, "never rests" mostly did not (M27).

**Pairs: which of two versions of the same bars?** A better question than a score, because both sides are the same song. How it went:
1. Old against new Expert+, two judges. The new one was slot B in all five folders: `critic.py` seeded its shuffle from the packet's size, so equal-shaped packets always got one order. (Fixed. It also means ours mostly sat in the middle slots in rounds 11-14.) Repeated with the slots swapped and two more judges.
2. Over four judges, enjoyment: bars 17-24 old 4-0, 42-49 (relay) old 4-0, 57-64 old 4-0, 1-9 old 3-1, 25-32 (figures) 2-2, with music 4-0 for new.
3. **Control on the judges**, with passages by loved human mappers. Same rhythm but every cut made a plain down or up (66e6, 32693): both judges chose the human both times, "clear". A tapping second hand added to a human one-hand line (29bdb, 1f8d6): on 1f8d6 they split, on 29bdb both said they would take my filled version but for one collision.

**So: trust pairs for shapes, not for how much the second hand plays.** They favour the fuller bar. Always swap the slots, and run a control before believing a new kind of question.

**Fault list: the most useful question so far.** One reader per half of the map. Give the player's own words as the standard, forbid scores and praise, cap the list, and ask for address, what the music does there, why it hurts, and the exact change with forehand/backhand checked. The first run on Expert+ gave 33 faults; I took about 28. Real ones no view had shown:
- inward claps (none in 34 of 35 top maps; I had added them on purpose as a "device");
- doubles a 16th before or after a snare that had no note;
- a rhythm pasted from bar 25 onto bar 29, where the riff is square;
- both sabers in one cell a 16th apart.
Turned down: replacing parallel sweeps every top map uses, and filling a rest held on purpose. `session.py ID hands` now lists the claps, shared cells and off-snare doubles, so look there first.

**A fault list needs a second opinion too.** I applied two rounds of lists (33, then 19 faults) and ran before-against-after pairs with two judges, slots swapped:
- 51-55 (doubles on the snare, no claps, no dead beat): after clearly better, 2-0.
- 9-14: *before* better, 2-0. The reviewer had called the 16th offsets in 10-11 "flams"; they were the guitar run. Restored.
- 25-32: split 1-1. Both said the syncopated doubles belong where the guitar has that rhythm (25) and not where it doesn't (29).

A reviewer who reads the drums first will square everything. Before moving a note onto the beat, check whether the guitar or voice attacks where the note already is.

**Do not over-trust it.** The critic gives several passages from loved human maps 3-6, so it is stricter than players on "the lead must be played" and probably blind to
what makes those passages fun. Winning a round means the known faults are gone. It does not mean a 9.5, and tuning a map to the critic would repeat the old mistake of mapping
to a number. Kyle's own ratings are the only real calibration, and there is one of them.

**A fault list removes character.** Two separate readers listed the same sideways sway (SO TIRED 77, Expert and Hard) as a serious fault. Two judges then saw it beside the "clean" replacement and both kept the sway: "the only real idea in either version". So: apply fault-list fixes for crossed hands, holes on loud beats and cuts inside arcs; before removing an *idea*, ask a pair.

**Control on the blind pairs (2026-12-22).** Three wins in a row (tests 15-17) looked too good, and the judges kept calling the winner "metronomic". So the human passages of tests 16 and 17 were also paired with a dummy: the same bar of home-cell cuts pasted eight times, clean parity, more cuts than the human (96 against 66 and 70). Two judges, slots swapped: **the human won all four votes, all "large".** So a judge does not simply reward density, a steady beat or comfort. What is still untested: whether these readers agree with people who play the maps.

**Can the judges tell a loved map from a disliked one? (2026-12-22, six songs.)** Same song, same audio, 8 bars from 40 % in, two human maps rated far apart on BeatSaver (0.92-0.98 against 0.36-0.64). Two judges per song, slots swapped (one for 30560).
9 of 11 votes went to the loved map: 7cdf 2-0, 2b874 1-1, 1a0b9 2-0, 1d742 2-0, b99e 1-1, 30560 1-0. Where the loved map had fewer notes (7cdf, 2b874, b99e) it took 4 of 6 votes; where it had more (1a0b9, 1d742, 30560) it took 5 of 5.
So the judges do better than guessing on clearly good against clearly bad, with a possible lean to the fuller map. Eleven votes is a small sample, and it does not show that they can order two good maps.

## Pairs lean toward the busier passage (2026-12-22)
A reader with eight bars in front of them sees no reason for restraint. In one pair the judge took the busier version, "clear", then changed the verdict after seeing both whole-song sheets. In the validity test the loved map won 5 of 5 votes where it had more notes and 4 of 6 where it had fewer. When two versions differ in density, give the judge `session.py <id> pace` for both and ask two questions: which passage, and which serves the song. Earlier density verdicts in the log were made without it.

## A second lean: tidy, uncrossed arms (2026-12-23)
In blind test 21 the judge counted the human map's crossed cuts against it. Top Expert+ maps have a hand over the centre in about 23 % of cuts, and players rate those maps highly. A judge reading text sees a tangle where a player feels a reach.
Take a named collision seriously (check it in `motion`). Ignore "too much crossing" as a general complaint.

## The judge cannot hear (2026-12-23)
Test 26: the first judge called four empty downbeats in a human map "missed notes". They were a choice: that mapper plays only the famous hook, gaps included. A second judge, letters swapped, was told that following only the tune is legitimate and that transcribed times
can be a 16th off. Same choice, same size. So the lean did not decide that pair, but the sentence is now part of every question (`critic.py pair` writes it; add it by hand to a human-against-mine question). Before believing a verdict about "missing" notes, print the
human map's raw note times and ask what tune they spell.

**The tool counts and asks (2026-12-23).** With two passages of the same bars, `critic.py OUT spec spec` now writes `ASK.md` too, puts cuts and doubles into the key, and warns when one side has over 20 % more cuts. Do not count by eye: I did for test 26 and was wrong on all four numbers.

## Control: does the judge reward doubles? No (2026-12-23)
Four thinner versions of my own map had lost in a row, so I tested the judge. Two versions of a loved human Hard map (39624, bars 16-23): as published (41 cuts, 5 doubles), and with 18 cuts added by hand so both arms play nearly every beat (59 cuts, 21 doubles).
The judge took the published one, "slight", in the passage and in the whole song: "eight doubles carry no accent and the hands do the same job"; in the original "one arm takes beats 1-2, the other 3-4" and the double at the new section "sounds like an arrival".
One vote, one song. It says a lost thinning is worth reading for its reasons, not to be waved away as the lean toward the busier side.

## Correction (2026-12-23): hidden stacks
Until now the map rows drew a stack (two blocks, one swing) as a single cut, and `ASK.md` never explained `•`. 54 of the 82 human passages ever judged held at least one stack; most held one to three. Four two-way
blind tests held many, and were judged again by one fresh judge each with stacks marked `²`:

| Test | Stacked swings, human | Before | Now |
|---|---|---|---|
| 21 (3dbbe) | 8 of 76 | ours, clear | ours, slight |
| 25 (27e38) | 8 of 52 | ours, clear | **human, clear** |
| 27 (2c785, Hard) | 5 of 34 | ours, slight | ours, slight |
| 29 (2185b) | 11 of 90 | ours, clear | **human, slight** |

The new verdicts replace the old ones: 17 of 29 votes since test 10. With one judge a side this cannot separate the stacks from ordinary judge noise, and a verdict that turns from "clear" to "clear" says one judge is weak
evidence either way. The older mixed rounds (r3-r14, t3-t6, cal1-2) were not run again; their scores for human passages may be a little low.

## Judge by feel (2026-12-23, the project owner's call)
"Stay away from automated scripts testing and judge based on how you feel, or how the subagent feels." So: no edits to reach a count or a share, and no verdict from one. Give the judge both films (`playthrough.py film`, copied into the
packet as `film_A.png` and `film_B.png`) and ask for the body: play each bar in your head, what do your arms do, power, flow, boredom, fatigue, surprise; can you name each arm's intent; best and worst moment; a mark out of 10 where 10 is the best mappers;
what separates it from 9.5. The first judge asked this way gave 6.5 and the most useful notes so far: "the idea is good but undersold", "the solos ignore the guitar's accents", "68 fizzles".

**Films: show both players.** The simulated player is repeatable, but a pattern can throw one player off for the rest of the song while the other copes. Play the map with `--player 0` and `--player 1`, put both films of both versions in the packet,
and tell the judge that a miss is a hint, not a verdict. Never pick the player that flatters your version.

**A mark out of 10 is not a gate (2026-12-23).** The whole-song critique gave SO TIRED Expert+ 6/10 twice. The same prompt then gave **6/10** to 2ab5b (Handclap, Expert+), a curated map that 98% of players liked, and called two of its choruses boring. One control is a small
sample, and the songs differ, but it is enough to say that this critic does not separate our map from a loved one, in either direction: it does not prove ours is as good, and a low mark does not prove it is poor. Use the critic for *where* and *why*, and for old against
new. Never quote its mark as the map's quality, and never wait for a 9.5 from it. Only a person playing the map can say that.

**A lone "slight" says nothing (2026-12-24).** Two versions of SO TIRED Expert+, identical but for five bars, went to two fresh readers with the letters exchanged. Both chose B, "slight", and each gave three good reasons for it. Three other pairs were asked twice the same way: there the same version won both times, once by "clear" both times, twice falling from "clear" to "slight".
So a "clear" has held up so far, and a single "slight" may be the letter or chance. Over that night 15 of 23 verdicts went to B, which chance could also give. Every earlier "slight" in the log, for or against, counts as undecided unless it was asked both ways. `duel.py` now always writes both orders.

## Can the critic recognise a 10/10? (2026-12-24)
Heavyweight 26-33 (the map the project owner calls 10/10) against my own blind draft of the same bars, never judged before: **the real one won under both letters, clear and clear**, with near-equal cuts (109, 106). Reasons given: events and builds against "one good bar repeated"; stacks on the snares thrown up as well as down; an arc across the whole width; the four doubled 16ths. Both called my draft smoother in the arms and still preferred the other. So the critic can tell a great passage from a clean one, and "smoother" alone does not win. Run this pair again when the prompt or the model changes: `critic.py OUT session:heavyweight-ExpertPlus:ExpertPlus:26-33 human:heavyweight:ExpertPlus:26-33`.

## A whole-song pair cannot pick a winner (2026-12-24)
The same old map was set against three stages of the new one, each under both letters. All six readers chose the version called B, all "slight". Eight-bar passages with one clear change do separate (M107-M111 won under both letters). So: judge **passages** for old against new; read a **whole song** only for where it is weak, and trust a complaint when readers of both letters make it.
