# How to map a song by hand with this toolkit

> **Read M123 and M124 first.** Plan the song's journey before the first note, and let the player play the lead instrument, every note of it on Expert+. No density figure outranks that.

For any model (or person) starting cold. Read this first, then `MAPPING_RULES.md` for the evidence behind each rule and `TOOLKIT.md` for every command.
Everything here was learned by mapping against the best human maps blind, being wrong, and writing down how. It is a way of working, not a recipe: no script places notes.

## The one idea
The player should feel they are playing the song. Every note needs a sound, the most important sounds need notes, and a passage also needs an **idea**: one way of moving that a player could describe
("both arms bounce, then sweep right"). Notes that are each justified and add up to nothing are the commonest failure, and the hardest to see from inside.

## What the user wants comes first
Ask for it, or take it from what they said, and write it at the top of `plan.md`: how dense or relaxed, which instrument they love, how hard, how showy. The same song can be mapped many ways. The toolkit
tells you what is in the song; the user's wish decides how much of it is played. No number in this guide is a target.

## The loop
1. **Hear the song before anything else.** `python agent_mapper/hear.py SONG` is the role map: who leads, what drives, how big each section is, which ones return, and where the tool has doubts. Open any part of it:
   `hear.py SONG 13-16` (each voice and how it plays, in words), `hear.py SONG 13-16 VOICE` (every sound: time, strength, length, pitch), `--png` (look at it), `hear.py SONG 0:24.98` (one instant).
   If the first line says the bar grid does not fit, fix that first. Then `hear.py SONG --plan`: paste it into the map's plan and **fill in every open line**: the wish, the journey, hands and movement per section. Settle each doubt by opening the voice.
   **Lead first, as far as the wish allows; the drive in the free hand; background gets lights or nothing.** A held sound is an arc or space. An accent is a bigger gesture. Where the lead's rate changes, the swings change. When a new lead rips in, clear the floor for it.
2. **Name the sections and give each a movement** before any note. Look at `strokes.py texture <human map>` to see how differently one map's sections move.
   **The difficulty decides how much of the important sound is played, never whether.** Expert+: every note of a lead run. Lower down: its accents, its rhythm, its first and last note. For orientation only, cuts in a median bar of top maps: Easy 3, Normal 4, Hard 6, Expert 7, Expert+ 9.
   **Give each section one motif** (M68): a figure of one bar, in one arm, tied to one instrument. Teach it, hand it over, make it heavier, give it to both arms, stop. If two bars of your section could be swapped and nobody would notice, you have none.
   **Say who does what for the next four bars** (M59, M64): "left keeps the beat, right plays the riff, then they swap". If the honest answer is "both arms, everything", choose again.
3. **Write a phrase** (2-4 bars), typed by hand: `33.1.0 L10↓ R20↓ kick`. Stuck, or reaching for the usual cut? `session.py ID next 33.1.0 R` shows what top maps cut from there.
   **Rewriting bars you already have?** `blank 58-60` takes the notes out and leaves the lights. Then run `check 58-60`: it lists tangles, silent notes, stray flashes and copied bars with their addresses. Clean means nothing is broken, not that it is good.
   **A build** gets more notes, not bigger ones (M52).
   **Write the loop, then answer it.** When the music's loop comes round again, bring the rhythm back with the hands swapped or new cuts (`rhythm`, rule M21). New rhythms in every bar feel random.
   **Read `session.py ID hands [BARS]`** (M2): which hand plays which sound, and lines passed L-R-L-R without a reason.
   **Read `session.py ID pushes` and the grid line of `songscore.py SONG` before writing** (M35): where the melody lands early, and whether the beat jumps somewhere in the song.
   **Then read `session.py ID figures`** (M26, M27, M29): a riff that returns should keep its shape and break once; it also lists the stretches without a double (a map with none is spending its landings everywhere) and the longest rests, so you can see whether they fall where the music opens up.
   **Below Expert+**, read M22, M23, S13-S15 first: same moments, new paths, no crossed arms, and check `travel` for same-hand cuts across the bar line.
4. **Read it back** against the instruments: `session.py ID hear a-b` first: it says which sound every cut plays and whose it is, names cuts that play **nothing a listener notices**, the lead's sounds left out, and big gestures on small moments, then `view`, `intent`, `arms`. Then ask: what is the most important moment here, and what does a player's body do at it? Then look at `motion` and write down the weakest thing in the passage, in one sentence. **Fix that before you show it to anyone.** I once sealed "the same dive five times in eight bars" as my own weakest point; the judge said the same and I lost. Next time I fixed it first, and won.
   **Then watch someone play it**: `playthrough.py play` and `film` (a simulated player trained on real ones). Go bar by bar and say what your arms feel: weight, sweep, a lunge, boredom, no breath. Fix what you feel, not what a number says. A film found a cramped cut I had used five times and eight bars without a breath; no check had.
5. **Check your habits**: `shape`. "Outside" is a question, not an error. "Hardly used here" names cuts you have forgotten exist.
   **When a judge or a list says "change this"**: take fixes for tangles, holes on loud beats and cuts inside arcs; before removing an *idea*, build both versions and ask a pair: `critic.py pair OUT ID@112 ID 33-41` sets step 112 against now, blind, with the whole-song sheets and the question (`CRITIC.md`).
   **Walls belong to the show** (M67): a flash beside the biggest slam, a roll on a drum fill, at a few moments that return. Nearly every top map has some.
6. **Light it by hand on the notes**: `@65.3.0 ring,center,left,right fL cut`, then `lights 65-66` and `lights texture`. Read a human show first: `lightview.py 1f333 188-190` (rules L1-L7).
7. **Ask where it is weak, before asking whether it is good**: run `session.py ID missing` (M120), then `critic.py whole OUT ID` and one fresh reader. Take at once: holes under a loud voice or riff, tangles, wrist rolls, an arm left idle, notes a 16th off in an easy map. Test as a blind pair: anything that changes an idea or a rhythm. The reader is usually right that a bar is weak and often wrong about the cure (M117, M118, M121).
8. **Ask a stranger**: a fresh critic on anonymous packets with human passages mixed in (`critic.py`, `CRITIC.md`).

## Kinds of movement to choose from
| Movement | What the arms do | Suits | Read one |
|---|---|---|---|
| Trading | hands take turns, out and back | verses, steady grooves | `strokes.py read 28240 85-88` |
| Together | both arms the same way on 8ths or quarters | choruses, riffs, dance beats | `read 2144 28-33` |
| Parallel sweep | L 2,0 ↘ with R 3,1 ↘, then both up and leaning back | riff accents, side-to-side groove | `read 2144 30-31` |
| Sway | both arms as one body: down right, up right, down left, up left (M44) | runs of doubles, a loud riff in 8ths | `read 2144 28-33` |
| Chase | both hands cut the same way across, one just behind the other, then both back (M54) | a groove, a loose bass line, pop and funk | `<zip of 3bcb2> motion 26-29` |
| Stomp and throw | both arms down on 1, 2, 3, one lane further each time, thrown up on 4 (M43) | the bar where the band comes back; once per return | `read 246e1 27` |
| See-saw | one arm up while the other goes down (S7) | a string of 8th slams, second time round, so the next slam lands; **not** a bar with a 16th run | `read 1fe6d 94` |
| Tune over beat | one hand owns the tune, height following pitch; the other keeps 1 and 3 (M59) | a hook everyone knows over a steady beat | sealed note `docs/blind/8553.md` |
| Beat and answer | one arm on the beat, the other a 16th behind it, same direction (M58) | a bass blast or stab that always comes late; a bar or two, not a whole passage (judges split) | sealed note `docs/blind/27e38.md` |
| Blast | one cut with a tail of links, `chain A H x,y` (M57) | a short sharp sound with space after it; rare outside bass music | `<zip of 27e38> motion 66-69` |
| One hand sings, relay | one hand has the whole line, the other rests; both meet on a double, then swap (M28) | a riff or lead line in the open | `read 1f8d6 22-25`, `read 29bdb 2-6` |
| Pair, answer, double | one arm plays a quick pair, the other answers, both land together to close the bar; swap roles when it returns (M64) | the ordinary bar of a loud riff, on every difficulty | `study.py 39624 16-23 --diff Hard` |
| **Pass the riff** | one arm cuts two, the other answers with one, without a break; the snare is a one-arm stack, not a slam (M71) | the first thing to try for a loud drop or chorus at Expert and Expert+ | `study.py heavyweight 3-4 --diff ExpertPlus`, then `27-33` |
| **The returning figure** | one big two-arm move (down, up, across, up) that opens the loud part and comes back varied or mirrored; trade the riff in between (M79, M80) | every song with a chorus that returns | `study.py heavyweight 73-94 --diff ExpertPlus` for how a return is mirrored |
| **Riff and answer** | A b A' b': two bars that rhyme with both arms, between them one arm answers, then the other arm (M89) | four loud bars that feel generic | `heavyweight_official.zip`, any groove; rule M89 for the worked case |
| **Sweep, hang, slam** | one arm crosses the body on an arc while the other plays, they trade, both rise, wait, fall through stacks (M90) | drums drop out under a solo; the bar before a big return | `heavyweight_official.zip` 39-41; rule M90 |
| **The walking run** | plain downs and ups, the pair one lane further each beat with the melody, then a burst (M91) | a shred or a fast fill | rule M91 |
| **Hold and pick** | one arm floats on an arc, the other plays four eighths, stacks the snare and lifts into its own hold; they trade every half bar (M96) | the middle of a groove that has gone on too long; a guitar over steady drums | rule M96 |
| **The run that breathes** | five alternating 16ths, a hole, five more from the other hand, then a stack or slam on the snare (M97) | strings, piano or guitar running 16ths in a loud section; a riff that returns and must grow | sealed note `docs/blind/28052.md` |
| **One arm riffs, one stomps** | one arm plays the riff in eighths, the other lifts and stacks the snares; they trade after two bars, and the fourth bar ends with both arms: down, up (M102, M118). **Try this first for a flat guitar passage: it won under both letters every time it was tried in this shape** | a loud groove that has become two-handed hits on every beat | rule M102; sealed note `docs/blind/2b1bc.md` (17 and 21: beats in one arm, off-beat bass in the other) |
| **The sway** | both arms swing side to side on the quarters for four to six cuts, then back into singles (M103) | long sung notes over a fast beat, 170 BPM and up; at 120 plain quarters feel underfed | `3b870` 46-47; `1fa48` 32-34; rule M103 |
| **Lift, hang, slam** | both arms up on the last hit, half a beat of air, both down through stacks on the downbeat (M100) | a gap before a downbeat; the end of a chorus | rule M100; `docs/blind/1fa48.md` 35-36 |
| **The staggered X** | left cuts down-right into lane 2, half a beat later right cuts down-left into lane 1, then both open out in the same order (M119) | a flat riff bar before a slam; a line with an off-beat answer; every top Expert+ map does it | `read 246e1 9`, `<zip of 47764> motion 14-14` |
| **The braid** | five 16ths hand to hand: out, cross, cross, out, stack (M120) | a fast lick or fill that would be one-hand flicks | rule M120 |
| **Land the windmill** | arms swap up and down for two beats, then one opposed pair of stacks on a held note, a rest, a pickup (M111) | a long run of equal eighths with no accent | rule M111 |
| **Lean with the lick** | in a fast run both arms walk across the grid with the pitch, one leap at the peak (M110) | a solo line or fill that clearly rises or falls | rule M110 |
| **Scoop, throw, hang, slam** | both arms rise, scoop low to one side, throw up through stacks, hang over the barline, slam (M109) | the answer to a hook when the chorus comes back for the last time; mirror it the second time | rule M109 |
| **Change of axis** | once a phrase, a sideways sweep with both arms, a bar of scissors, or a hand in the far lane (M104) | the last beats of a figure that has just returned | `python agent_mapper/surprises.py`; rule M104 |
| **One arm holds the voice** | one arm keeps the sung note as an arc, the other plays kick and snare; both fall on the stressed word; trade when the figure returns (M106) | slow songs, 80-110 BPM, with long sung notes | `docs/blind/23571.md` 40-45 |
| **Both arms roll** | two to eight fast plain reversals with both arms as one, then a single-block hit (M95) | a snare fill, the last beat before the return | Heavyweight 26; sealed note `docs/blind/21d5b.md` |
| **The riff that returns** | a two-bar figure that closes on itself, brought back exact or mirrored wherever the music repeats; only its last bar grows (M86). Check with `session.py ID returns` | every song | `session.py data/topmaps/heavyweight_official.zip returns --diff ExpertPlus` |
| **Two pendulums** | each arm swings once a beat, one of them half a beat late: a full stream with calm arms; move the offset, not the speed (M84) | fast songs, verses that must keep moving, any place where one arm is overworked | `study.py popstars 44-45 --diff ExpertPlus` |
| **Steering wheel** | opposed doubles, down-right against up-right and back, held for a bar or two (M85) | a word or riff that turns, a chorus that needs its own body | `study.py popstars 46-47 --diff ExpertPlus` |
| Mirrored return | the section comes back with left and right exchanged, cut for cut (M72) | second verse, second drop | `study.py heavyweight 26-28` beside `50-52` |
| Slams beside trades | a bar of doubles on the beat, then a bar of 8ths traded between the arms (M64) | choruses, first drops | `study.py 39624 42-43 --diff Hard` |
| Stack | one arm cuts two blocks in line with one swing, `R20+21↓`, then a little space (M66) | a loud hit that belongs to the arm already leading | `strokes.py read 28240 65-72` |
| Stream | alternating 16ths that walk across the lanes | runs, solos | `read 27a13 79-80` |
| Hook | a flat pair out and back, returned to | a sung or played catchphrase | `read 2b1bc 71-74` |
| Hold and air | one big double under arcs, then nothing | the loudest entry, a last chord | 28240, map bar 89 |

## How the arm works
- Down cuts low, up cuts high. The hand should already be where the next cut starts.
- Each cut reverses the last one. A roll of 45° or more needs time or a reason.
- Lead into a sweep from the inside: R 2,2 ↑ then R 3,1 ↘, not from R 3,1 ↗.
- Cross the centre on down cuts; about a quarter of human swings do. Make room first: the other hand goes to its **outer** lane or across too, not beside you in the inner one (S19, Expert+). After L ↖ the long way back is 2,0 ↘, not always 1,0 ↓ (M42).
- **Don't sweep into a cell the other hand needs a 16th later.** R 1,0 ↙ then L 0,0 ↓ or L 2,0 ↘ a 16th apart tangles. Same beat, neighbouring lanes, one hand sweeping inward: also tight.
- A run of doubles lifts on the side where it landed. Ups that always return to the same cell look stamped out.
- Downbeats have three shapes, not one: home, sweep left, sweep right (M38).
- Small sound, small stroke: R 1,0 ↙ then R 2,0 ↗. Not every up cut goes to the top.
- Fast is fine when the shape is simple: a clean down-up, low to high.

## Mistakes already made, so you need not repeat them
| Mistake | What it looked like | What to do |
|---|---|---|
| Reading quiet drums as a rest | the loudest guitar solo in the song had no notes | trust `★ SOLO`, not loudness |
| Filling every detected attack | 90 swings where the human used 36 | pick the line that matters |
| Loud section = many notes | six doubles where the human held one | weight comes from size, hold and the gap after |
| Both arms on every beat | over half my cuts sat in doubles (top maps about 0.27), so no double was an accent; no judge named it, a count did | `check` prints the share; hand the line from arm to arm (M64) |
| Thinning by silencing one arm | the other arm ticked on alone: a hole at full volume, lost three pairs of three | rest both arms together, or turn doubles into singles (M62, M63) |
| Every note justified, no idea in the section | a chorus split syllable by syllable between hands | choose the movement first |
| Living on ten cuts | shapes that are clean and dull | `next`, `shape` |
| Mapping to a statistic | diagonals added to reach a share, and it zigzagged | numbers describe, never aim |
| A new rhythm in every bar | clever bars that never add up to a groove; I did it again in blind test 28 with this row already written | `rhythm`: answer the loop, mirrored; hold one rhythm for the phrase and vary the arms (M65) |
| Even weight in every bar | nothing feels like an event | thin wide bars, then one full one (M20) |
| A device sits in the notes and is never used | "one hand sings" was in this guide for a day while my riff bars had a second hand tapping along | after a section, go down the movement table and ask of each row: would it suit a bar here better? |
| One line passed L-R-L-R | the hands took turns on a single guitar line because it is the easy way to stay legal | give a hand the phrase, hand over where they meet or the music changes (M2) |
| Variety by odd cell | up cuts on the floor and down cuts at mid height, to widen the vocabulary; both blind judges called it cramped | down low, up high; vary the lane and the angle, not the length of the swing |
| Doubles sprinkled evenly | every phrase start and many beats had both hands, so the drop felt like the verse | single voice first, doubles only where something lands (M29) |
| "Reviewed" meaning "searched for error marks" | faults the player saw in seconds | read each bar against the instruments |
| The default return | every up-and-out cut came home to the same down cut; judges said "safe", "generic" | `hands` prints your share beside the top maps' (M42) |
| Swapping in what humans do most | matched answers replaced by the commonest human follow-up: lost 8-0 | counts show gaps; judge every swap on its own (M39) |
| Thinning to break a run | deleted notes to stop long even 8ths; the holes were worse | change the movement, keep the notes (M40) |
| The return played like any other bar | the band slams back and the map does what it did before | one event found nowhere else, and pay it off in the next bar (M43) |
| Copying a rhythm to a bar whose music lacks it | syncopated doubles from a syncopated riff pasted onto a plain chug | check that the guitar or voice attacks there |
| Two devices I never looked for | no stacks and no walls in five maps, after 28 blind tests, because I compared only what my views showed | count every element in the raw files of the top maps against yours; an exact zero across all of them is a fault in the tool, not a fact |
| A device no view shows | top mappers accent with one-arm stacks; my rows hid them, so I neither used them nor credited them, and two blind wins rested on that | when a human passage looks odd or thin, print its raw notes before judging it |
| Trusting a tool that looked right | a human map read from the wrong bars for three rounds | check a view against raw note times when tempos differ |

## Is the toolkit helping?
Ask this at every step. When you do something twice by hand, keep a fact in your head, or are surprised by a human map, the toolkit has a gap: fix it, then log it in `TOOLKIT_LOG.md`.
Known gaps now:
- Fast or distorted runs have rough pitches.
- `playthrough.py` plays the map with a simulated body (Robo-Saber). It misses a block or two by chance, so a single stumble is a question; a stumble where the path also looks forced is a fault. It hears no music.
- The drum detector stamps some songs' hits up to 25 ms early. The grid allows for it; do not move notes to follow it.
- The critic reads notes, not sound, and rates some loved human maps low.

## How good is a map made this way?
The honest measure is a blind pair against the human map of a song you have not opened: seal your reasons in `docs/blind/`, map 8 bars, two judges with the slots swapped.
Twenty-nine such tests so far (2026-12-23). Since test 10, 17 of 29 votes went to ours, one or two judges a test (test 28 is not counted). That is after a correction: until test 29 the packets showed a human's stack of blocks as one plain dot. Four tests with many stacks were judged again with the stacks visible, and two of the four went over to the human, one of them from "clear" to "clear". A mindless control lost 0-4, so the question discriminates. But judges lean toward the busier passage and toward tidy, uncrossed arms, and they cannot hear (`CRITIC.md`), so some of those votes are worth less than they look. All of it is on paper, over eight bars at a time. Nobody has played or heard any of it. No other model has tried this guide yet.

## Practical notes
- `songscore.py` on a new song separates the instruments on the GPU and needs about 20 GB of its memory. Score songs one at a time: two at once run out. If its bars feel like half bars or two bars, `--grid try` before you start.
- Look at `session.py <id> motion a-b`, four bars at a time. Long straight lines from note to note flow. A little curl before a note is a hook: the hand goes past it and comes back (S17).
- Read the whole song on one page with `session.py <id> pace` before you call a section done: do the peaks and valleys follow the song (M51)? Then ask one fresh reader the same question with only that sheet.
- To find where to work next, give a fresh reader every section of the map and ask only for the three weakest and why (section ranking). Two readers in opposite orders agree on the bottom, not on the middle.
