# Mapping rules

What makes a map smooth and musical, learned from the top human maps. Each rule says where it came from and how sure it is.
Rules guide choices; they are not gates or targets to hit. "Measured" = counted over the 40 maps in `data/topmaps` (131 difficulties)
with the BeatLeader analyzer (`agent_mapper/swingdump`). Rules from the blind tests get a human example and a counter-example.

## Smoothness (how the arm moves)

**S1. Down cuts sit low, up cuts sit high; the arm travels with the swing.** Measured.
Human down cuts are in the bottom row 97 / 93 / 83 % of the time (Normal / Hard / Expert+). Human up cuts are in the middle outside cell
48 / 47 / 36 % and the top row 29 / 30 / 47 %, only 18 / 20 / 14 % in the bottom row. About three quarters of human row moves are low-down
to high-up or back. Expert+ favours the full-height swing (bottom to top row).
**Don't overdo it (2026-12-23).** I turned this into a habit: 69 % of SO TIRED Expert+'s up cuts began in the top row (39 top maps: p10 27, median 48, p90 73) and none in the bottom row, so every swing was the same tall stroke. Heavyweight (built into the game, the
project owner's 10/10) has 24 % low, 57 % middle, 19 % top: short swings through the middle row while the riff runs, the top row kept for accents. `check` now prints your share.
*Counter-example:* the first SO TIRED ROCK set put 96 / 67 / 52 % of up cuts in the bottom row, so the hand had to drop before every up cut.

**S2. The next cut reverses the last one.** Measured. Mean wrist rotation between swings is 24° in human Expert+ (p10-p90 18-30°), and
swings that roll more than 50° are 9 % (3-17 %). The first SO TIRED Expert+ had 47° and 35 %.
*Counter-example:* its bar 4, left hand up-left then straight down. The true opposite of up-left is down-right.

**S3. Straight cuts in the outside lanes are not free.** Measured (the analyzer's model of real players' swings). A straight up cut in the
bottom outside corner followed by a straight down in the middle outside cell rolls the wrist about 80°, although the arrows are opposites.

**S4. Lane 1 is open to the right hand (lane 2 to the left) for down cuts.** Measured: 33 % of Expert+ down cuts. The two centre middle-row
cells stay almost empty (0-2 %), because they block the view.

**S5. Smooth is not the same as unchanging: vary the stroke.** Measured + blind test 1. Only 22 % of human Expert+ swings repeat the cut and
cell of two swings earlier (p10-p90 12-30 %). *Human example:* The Phoenix bar 37, left hand: six swings, six different places.
*Counter-example:* my blind chorus, 59 %: clean strokes in the same two spots, and dull.

**S6. Let the hands cross the centre.** Measured + blind test 1. A quarter of human Expert+ swings (12-32 %) have the left hand in lanes 2-3 or
the right in 0-1, usually a down cut that sweeps inward (L ↘ at lane 2, R ↙ at lane 1) while the other hand is out of the way, then
back out on the up cut. *Human example:* The Phoenix 36.2.0 L and 36.3.0 R. *Counter-example:* both of my maps, 0 %.

**S7. Doubles may go opposite ways.** Measured + blind test 1. 42 % of human Expert+ doubles have one hand up and one down (25-53 %).
*Human example:* The Phoenix 38.2.0. *Counter-example:* both of my maps avoided it entirely and lost patterns for nothing.
*Re-measured 2026-12-23 with BeatLeader's analyzer:* both arms the same way (up or down) in .38 / .52 / .65 of a map's doubles (Expert .46 / .61 / .85, Hard .57 / .66 / .75). I had written this rule and still
made .75 in SO TIRED, .90 in its riffs: every double a slam. Remedy: keep the slams for the arrival; the **second** time the riff comes, leave out one cut of one hand, and the arms go opposite ways from there until you
leave out another. SO TIRED 29 and 31 done so: preferred ("slight", one judge), and the slam on 32 counts again. `check` now shows the share.
*Judged in SO TIRED 29-30, one judge, new version preferred twice (Expert "clear", Hard "slight, leaning clear"):* the riff's second time, one hand skips the snare, the arms go opposite ways for a bar and a half, and the next parallel double "feels like an arrival". Give the hand left alone on that snare a big cut, and bring the other hand back into step by leaving out one more cut just before the slam. *Its limit (one judge, old version preferred):* Expert 69, where I thinned a running 16th figure to get opposite arms: "the run has a hole and limps". Take the cut out of a string of 8th-note slams, never out of a run. Six pairs by now: four wins, all in strings of 8th slams; two losses, both in bars with a 16th run (Expert 69, Expert+ 67: "swing into space the other has only just used").

**S8. A wrist roll needs time or a purpose.** Measured. Share of human swings that roll more than 45°, by the time since the last cut:
under 0.25 s 7 %, 0.25-0.5 s 12 %, 0.5-1 s 20 %. The first SO TIRED Expert+ rolled on 42 / 59 / 53 %.

**S9. Held sounds are arcs.** Blind test 1; all 16 v3-format Expert+ maps use arcs (about 6 per 100 notes). *Human example:* The Phoenix 38.1-38.3.

**S10. The parallel sweep.** Measured. R 3,1 ↘ is 4 % of human Expert+ swings and all 35 maps use it; 77 % of the time it is half of a double, usually with L 2,0 ↘ beside it (mirror: L 0,1 ↙ with
R 1,0 ↙). Mappers come into it from the inside top (R 2,2 ↑, 42 %) and leave to the same place (48 %). It is allowed about 50° of roll, twice the usual.
*Counter-example:* I swept with R 3,0 ↘ out of R 3,1 ↗ for 77-84°.

**S11. Short strokes exist.** Measured. R 2,0 ↗ (1.6 %, 32 maps) comes from R 1,0 ↙ with only 15° of roll: a low bounce for a small sound. S1 describes the big swing, not every swing.

**S12. Keep a wide vocabulary.** Measured. Human Expert+ uses about 18 different cuts in any 100 swings (13-25); a whole map has about 31 (22-45). My first 41 bars had 10 before I looked.

## Music (what the notes play)

From Kyle's review of the first set; the blind tests will confirm, sharpen or correct these.

**M1. Every note names the sound it plays.** No sound, no note.
**M2. The lead hand plays the lead instrument, and climbs when the line climbs or builds.** The other hand plays what supports it.
A philosophy, not a hard rule (from the player, 2026-12-22): there must be a reason for which hand plays what.
- The lead can swap. Swap where something changes: a new phrase, a new instrument, or a beat where both hands meet.
- Don't pass one instrument back and forth note by note. If one hand can play the line comfortably, let it play a few notes in a row.
- Never even out the hands for its own sake. An uneven split is fine.
- *Exceptions:* runs too fast for one hand, and hands that play different sounds (right on the drum, left on the off-beat keys). Two blind judges, slots swapped, preferred the one-hand phrases in both Hard passages and the shared 8ths in Normal.
- *By difficulty:* in human Normal and Easy maps one hand almost never swings twice within 0.3 s. There, a hand can keep a phrase of quarter notes, but 8ths are shared. In Hard, one-hand 8th runs exist and are short.
- Top maps do bounce at times, more in the lower difficulties: middle map 6 % of notes in Expert+, 27 % in Expert, 33 % in Hard.
**M30. Off the beat only with a sound under it.** Three readers, two judge rounds on my own map. A note a 16th beside a strong snare feels late unless a guitar or voice attack is there. If there is one, keep it: it is the riff. If only a soft key or bass note is there, slide it to the snare. A rhythm that fits one bar must be checked again in every bar it is copied to.
**M31. No inward claps.** Both hands cutting towards each other in neighbouring cells: 1 of 35 top Expert+ maps does it. Sweep outwards, or both the same way.
**M32. A hand holding an arc doesn't cut.** 0 of 18 top Expert+ maps that use arcs have a note inside an arc of the same hand. The other hand is free to play underneath. `hands` prints any case.
**M33. In Normal and Easy, both hands on one beat go the same way.** Share of doubles with one hand up and one down, median of the top maps: Easy 0.04, Normal 0.11, Hard 0.33, Expert 0.36, Expert+ 0.42. It creeps in when the two hands drift out of step; fix it by dropping or adding one single note before the run, not by breaking the swing.
**M34. When the band stops, stop.** In SO TIRED 82.1 drums and guitar drop out for half a beat. Two judges preferred the version that leaves it empty and re-enters with both hands on the snare over an unbroken stream: the stream after it then lands. One case, not measured across maps.
**M35. When the song pushes, push.** A voice or riff that lands a 16th before the bar and rings over it: cut the early note, often with both hands, and leave the downbeat empty. Where two or more melody instruments land early together, the human cuts it 62 % of the time in 1f913, 42 % in 2f365 (62 % with three instruments), 35 % in 1f333, and 0-14 % in seven of the other eight songs (28240 has too few to say), so it belongs to songs that are built on it. Two blind judges named it as the first reason the human's 2f365 beat mine. `pushes` lists them; the bar score shows them as an attack in the last column and a `~` at the start of the next bar. **One leading voice is enough:** in 271dc the human cuts the singer's early note 69 % of the time (30 % for any 16th before a beat) and leaves the beat after it empty; in 39624 51 % (10 %); in 1f767, 1f8d6 and 29bdb never. `pushes` marks these "lead".
**M36. The loudest bar gets both hands.** In 2f365's first full chorus bar the human writes a double on every 8th from beat 3; I had one hand singing and the other ticking quarters, and both judges heard the energy drop where it should rise. The peak is where the arms work together, not where one hand gets busier.
**M37. A repeat may keep its rhythm only while the song does.** M26 stands (a riff returns), but when the voice sings something new over the same chords, an exact copy reads as a stamp. Human answer in 2f365 45-46: the same 8ths, but one hand carries a whole bar and hands it to the other.
**M38. A downbeat has three down shapes, not one.** Top Expert+ maps land both arms at home (10↓ 20↓, 440 times), both sweeping left (01↙ 10↙, 301) and both sweeping right (20↘ 31↘, 299). I used home for 22 % of all doubles (top maps 9 %, high end 16 %), eight bars in a row at SO TIRED 35-42, and never once the left sweep. Replacing a third of them won 6-0 with two judges: "one danced phrase" against "a template". Choose the side the arms are already travelling to, and leave along the same line: after ↙ go up ↗ or ↑, not ↖ from the same cell. The way out matters: after L 01↙ the human left hand goes to 12↑ (294 times) and rarely 02↑ (95), after R 31↘ to 22↑ (299) and rarely 32↑ (97): one lane inward. Going straight up from the same lane was called cramped by both judges every time I did it. Keep home for the hit that should feel square. `hands` prints the commonest double and bars that open alike. The way in matters too: do not sweep ↙ with the left right after ↖ in the same cell (80-93° of wrist, disliked every time).
**M39. Two hands that move together should look like one gesture.** After both arms sweep right (20↘ 31↘), I swapped my answer (both thrown up-left, 02↖ 12↑ or 02↑ 12↑) for the commonest human one (01↖ 22↑). It lost 8-0 over four passages and two judges: "two unrelated notes" against "one big gesture". Same angle and same height, or clearly opposed; not in between. The close lift 12↑ 22↑ after a home double was liked. **The wider lesson: a count of what humans do most often says what is normal, not what is good here. Use it to find what you are missing, then judge the swap in its passage.**
**M40. A hand on even 8ths for many bars is a warning, and deleting notes is not the cure.** Both judges of blind test 12 called my chorus "a tidy metronome". Measured: the longest one-hand run of even 8ths in a typical top Expert+ map is 13 swings (high end 26); SO TIRED Expert+ had 41. Simply thinning the hand to beats lost 4-0 in two of three passages ("removes notes without giving the remaining ones more meaning") and split 1-1 where it made one bar set up the next. So: leave a run alone while it carries a loud, driving section, and break it with an *idea*: a figure the guitar or voice really plays, both arms together for a bar, a held arc that lands. Check the idea against every instrument first: I put the guitar in threes over the beat in SO TIRED 64 and lost 2-0, because the pattern left the bar's strongest hits (2.2, 3.1, 3.2, where bass, voice and keys enter together) empty. A figure earns its gaps only where the song has gaps. A peak is a different movement, not the same one with more notes.
**M41. Take one gesture from the words.** "Fly": both arms thrown up and out, held over the bar line, dropped wide on the next downbeat. Both judges of blind test 13 named it the best moment of my version, including the one who preferred the human map. One such moment per section, on the word people sing.
**M42. The long diagonal across the body, where there is room for it.** After an up-left cut the top maps' left hand returns to 20↘ (32 %) more often than to 10↓ (27 %): one line, swung out and back. Mine went home to 10↓ 53 % of the time, and every judge of blind tests 12-14 called the result "safe", "generic" or "a default pattern". A hand crosses the middle on 25 % of swings in a typical top Expert+ map; mine did on 11 % (lower than 94 % of them). Retyping 43 returns by hand won 2-0 where the other hand was away (4-7), lost 0-2 where both hands hit together in neighbouring lanes (47-52), and split elsewhere. **So: reach inward when the other hand is resting, high, or two lanes off; go home when it lands beside you or a 16th apart; and never three 20↘ in one bar.**
**M43. When the band comes back, do something the map does nowhere else.** In 246e1 the human answers the return with three double stomps on beats 1, 2, 3, each a lane further along; both judges called it the highlight. I gave SO TIRED 57 (first drums after a bar without any) the same treatment in my own shape: both arms down left, centre, right, thrown back together on 4. It beat a busier bar 2-0: "it has an idea and puts it in the right place". Repeated downs are fine at half a second apart when each lands on a kick or snare. One event per return, not one per bar; and the next bar must pay it off with both hands on the backbeat.
**M44. In a run of doubles, both arms travel as one body and lift on the side where they landed.** Down right (L 20↘ R 31↘), up right (22↑ 32↑), down left (01↙ 10↙), up left (02↑ 12↑). My earlier bars moved the downs but sent every up back to 12↑, or came home to 10↓ 20↓ three times in a bar: "the downs move but the ups are glued to one cell". Same rhythm, same hands, only the cells retyped: 6-0 over three passages with two judges, all by a slight margin except where noted in the log. The price is more wrist roll (up to 54°), fine at 8th-note speed here, so keep it to the runs that deserve it.
**M45. A fill is played, not summarised.** When drums or voice run in 16ths into a new section, pass them between the hands one note per hit, climbing or crossing the grid, and then land both arms on the downbeat. In 275e3 the human's run at 33.4 (left down, right down, left up, right up) was called the best idea of either version; I had put two doubles there. Their miss was the landing (one note on the crash). Do both.
**M46. A riff that comes back gets one figure that comes back.** SO TIRED 49, 51, 53 and 55 carry the same guitar turn (three 16ths, three 16ths, a landing on 3). I had mapped four unrelated bars, and both readers who ranked the eleven sections put that one last. Now: R-L-R, L-R-L, both arms land and hold, released on 4; home, then left, then right, then wide. 2-0 in each of Expert+, Expert, Hard and Normal, all "clear"; each in its own rhythm (16ths, 16ths, 8ths, quarters), never thinned from the harder one. Land straight down in the shifted lanes: ↙ or ↘ landings twisted the wrist 55-75°. *Limits, from the same judges:* the fourth return "feels copied", so the last one breaks out of the hold (split 1-1). *How to find them:* read the lead row of every other bar side by side before typing any of them.
**M47. When the drums stop but the lead keeps running, keep running.** Three readers called the 16th stream in 56 filler and asked for a held arc over bass notes. Typed and judged, the hold lost 2-0: "the loud guitar run is ignored", "lone off-beat 16ths feel like mistimed notes". Open the start of the run (31↗ 01↖, not two hands scrubbing 20 and 10) and leave a breath before the crash. *Method:* a reader's complaint is a place to look, not an instruction; only a pair decides.
**M3. A solo is a showcase, never a rest.** When the drums stop, the bar's loudness falls. Read the `★ SOLO` mark, not the loudness.
**M4. A big hit can be one big gesture, with air after it.** Blind tests 1 and 5. 28240's chorus (score bar 45), the loudest entry in the song, opens on a single double held by arcs in both hands, then a gap;
I wrote six doubles there. Two band stabs in The Phoenix bar 35 are a single hand sweeping flat across the
whole track and back, not two doubles.
**M5. Hand roles are not fixed.** Blind test 1, one example so far. The hands swap and share the lead within a phrase. This qualifies M2: a lead hand suits a
single rising line (Kyle's example), not every bar.
**M6. Spotlight a lead line by giving it one hand.** Blind test 2, and Kyle's review. One hand plays the line alone across the whole track while the other rests,
then the hands swap and the phrase is mirrored. *Human example:* Fallen Kingdom bars 22-29, 36 swings. *Counter-example:* my blind version, 90 swings, every attack
filled, no idea in it. It is a special effect: 15 of 35 human Expert+ maps have a one-hand run of six or more swings, usually a few times per map.
**M7. An attack in the score is not a reason for a note.** Blind tests 1, 2 and 3: those humans played fewer notes than I did (57 v 61, 36 v 90, 55 v 78). Test 4 went the other way (86 v 73), so this is about choosing, not about using fewer notes. Choose the line that matters and leave the
rest. This limits M1: every note needs a sound, but not every sound needs a note. `intent`'s "unanswered" list is for finding missed moments, not for filling.
**M8. Contrast makes sections.** Blind test 2, one example so far. A sparse, wide passage beside a dense one is what makes both feel like something.
**M9. In a trading section, doubles are punctuation.** Blind test 3; blind test 4 shows the other kind of section, where both arms move together throughout. Hands alternate on the 8ths and a double marks the biggest hit of the phrase.
The share varies a lot between mappers (16-57 % of Expert+ swings are in doubles), so this is a style to choose on purpose.
**M10. Space can build tension.** Blind tests 3 and 4. Shut Up and Dance 28-34 goes from 8ths to quarters to an empty beat and a half before the stop. Legends Never Die gets emptier in the bar before the band stops, not busier.
**M11. Give each section one way of moving, chosen before any note.** Blind test 4 + measured. Within one human Expert+ map the share of swings with both hands together ranges widely
between 4-bar phrases (p10 to p90 spans 0.49 of all swings, median map), and neighbouring phrases are only a little more alike than distant ones. So sections do not share one house style.
Ask "is this trading, both arms together, one hand singing, or a stream?" first. *Human example:* Shut Up and Dance: verse 77-84 has no doubles, chorus 89-104 is 75-100 % doubles.
*Counter-example:* my blind chorus, where every note had a reason and the section had no idea.
**M12. Do not repeat a bar straight away; you may bring it back later.** Measured. A bar with (nearly) the same notes as one in the previous 7 bars: 1 % of human Expert+ bars (0-7 %). As one 8 or more
bars earlier: 10 % (0-31 %), and a further 6 % are its mirror image. Ten of 35 maps never bring anything back exactly. When a chorus returns, reuse, mirror or vary it on purpose.
**M13. A plain figure becomes new by sliding one hand a 16th.** Blind test 4, one example so far. Shut Up and Dance 30-31: both hands play the same down-up, the right a 16th later.
**M14. Streams walk.** Measured + read. In alternating 16th runs of 12 or more (85 runs in 17 maps) each hand uses about 3 lanes, down cuts stay in the bottom row (88 %), up cuts go high (91 % middle or top),
and a hand repeats its cut from two swings ago only 31 % of the time. *Human example:* `strokes.py read 27a13 79-80`.
**M15. One bright sideways figure can be a hook.** Read in 2b1bc 71-74, 3bcb2 52-54, 47764 121-122: flat cuts out and back, passed between the hands and returned to. Most maps have almost none (median 1 % of swings), so it stands out.
**M16. A fill can belong to one hand.** Blind test 5, one example so far. In 28240 score bar 44 the left hand keeps the beat while the right plays the last quick notes alone.
**M17. Give a repeating figure's high note to one hand's up cut.** From SO TIRED 33-34, my own work, not yet confirmed in a human map. The arpeggio peaks on the second 16th of each beat and
dips on the fourth, so one hand goes up on every peak and down on every dip while the other plays the notes between.
**M18. Give a stream one shape and keep it for the run.** Measured, 15 human Expert+ maps with 16th runs of 12 or more. There is no common direction: in some maps both hands drift across the track together
(27a13, 2144), in others they open and close like a breath (21d5b, 28052). Neighbouring cuts of the two hands sit one lane apart (46 %) or three (29 %), almost never in the same lane (2 %).
A repeated note suits a stream that stays put with small same-lane hops: `strokes.py read 27a13 80`. *Counter-example:* my first runs in 65-84 alternated in the same two spots and had neither shape.
**M19. Vary density between phrases on purpose.** Measured. Swings per phrase vary by 0.19 of the mean in the median human Expert+ map (0.10-0.31). `texture` prints yours and the longest stretch without a change.
*Counter-example:* my bars 49-84, every bar 13-15 swings because every bar of the song is "loud".

**M20. Save it for one bar.** Blind test 6, one example so far. Inside a phrase, thin wide bars make one full bar feel like an event. *Human example:* 1f913 score bars 47-50, 7, 8 and 8 swings, then nine 16ths on the
drum fill and silence. *Counter-example:* mine, 8-11 in every bar. A thin bar has to travel instead: crossing cuts, one hand up while the other goes down.

**M21. Rhythms return; positions do not.** Measured, and the biggest miss so far. In the median human Expert+ map 62 % of bars have a rhythm already heard in an earlier bar (31-80 %), 39 % with the same hands or the hands
swapped (9-54 %). M12 is about repeating *notes*; the *rhythm* is what gives a section its groove. *Human example:* `strokes.py rhythm 2144`: bars 35-55, the second verse and chorus, replay the rhythms of 11-33 bar for bar
with the hands swapped. *How:* find the song's loop (often four bars), write the first pass, then answer it with the same rhythm, mirrored or with new cuts. *Counter-example:* my SO TIRED had 26 % and a critic kept writing
"the good ideas appear once and are not developed". I had taken M12 to mean every bar must be new.

**M26. A figure comes back whole.** Measured, after a blind reader named it. A figure is 4 or more successive swings of one hand with the same cells, cuts and rhythm (a mirror in the other hand counts). Share that returns within 8 bars in top Expert+ maps,
p10 / p25 / p50 / p90: 4 swings 2 / 9 / 11 / 24 %, 6 swings 0 / 3 / 8 / 16 %, 8 swings 0 / 1 / 5 / 13 %. My SO TIRED had 6 / 1 / 0 %: same riff, same rhythm, new cells every time, which reads as shuffling. *How:* give a returning riff one shape,
play it again whole or mirrored, then break it once where the music breaks. This narrows M21 (positions need not return for most bars; for a signature riff they should) and does not cancel M12 (not the very next bar).

**M27. Hold back before something exposed.** Weakly supported. Ordinary rests, up to two beats, were already at the human median in my maps. Pauses over 1.2 s come 0 / 0.7 / 2.0 times a minute in top Expert+ maps (p10 / p50 / p90) and 0.3 / 1.8 / 6.0 in Normal; my five maps had
almost none. Several good maps have none either, so this is an option, not a duty. *How:* land the phrase with both hands, stop, let the bare guitar or voice begin into silence. Not in a showcase, and not because the drums drop out. *Two traps I fell into:* counting rests in bars makes a slow song look too full;
and a cut-off at 1.0 s sits right on this song's two-beat rest (0.98 s), which made a normal map look as if it never paused. Try several cut-offs before believing a count.

**M28. A riff can be a relay.** Read in 29bdb 2-6 and 1f8d6, then measured: rare in general (runs of five or more cuts by one hand hold 0.4 % of swings at the median, 2.7 % at p90), a signature in maps that follow a riff (13 % and 5 % in those two). One hand carries the line alone, the other hangs still,
both meet on a double where the harmony changes, and the other hand takes over. *Human example:* `strokes.py read 29bdb 2-6 --diff ExpertPlus`. *How:* write the lead line for one hand first, check its sides alternate and end where the next hand can meet it, and only then add the double. It needs a clear line and thin drums.
*Counter-example:* my SO TIRED 42-46 had the right hand on the guitar with the left tapping along; five bars of that and nobody could tell who was leading.

**M29. Save the doubles: a line is one voice.** Read in 27a13 67-73, then measured. Top maps go long stretches in which the hands never cut together: the longest is 6 / 12 / 24 s in Expert+ (p10 / p50 / p90), 8 / 17 / 32 in Expert, 8 / 19 / 49 in Hard, and such stretches over 5 s fill 21 / 42 / 47 % of the median song.
My SO TIRED never managed 5 s in Expert+. Its total share of doubles was normal; they were spread evenly, so none of them said anything. *Human example:* `strokes.py read 27a13 67-73 --diff ExpertPlus`: the guitar solo in single cuts, the hands passing it on in twos, thinner still in 75-78, and then
the 16th run at 79 is an event. *How:* mark the passages with one clear voice (a sung line, a solo, an intro building up) and keep them single; put the double on the landing that ends them. To undo a double, slide one hand to the next sound (an 8th later) and the sides stay right.
*Counter-example:* my intro had seven doubles before the first big hit at bar 9. Now it has none until the shred's last cut.

**About M28 and M29: true of human maps, not yet shown to improve mine.** I rewrote SO TIRED 1-7, 17-23, 42-46 and 57-60 to follow them, then took it back. Four blind judges preferred the old bars, but a control showed those judges favour a busier second hand even over loved human maps, so that proves little.
What decided it: the player had asked for a lead hand *with* the other hand supporting. Use them when the song and the request call for it, not to reach the median. The trial version is kept, and only someone playing both can settle it.

**M23. Lower difficulties have their own hand.** From the top maps' own Normal and Easy (binned cuts): R 2,0↓ 29 %, 3,1↗ 24 %, 2,2↑ 9 %, 1,0↙ 8 %, 3,0↘ 6 %; left is the mirror. The commonest pair by far is ↓ then ↗ (37 % both
ways), then ↓↑ (24 %). Half the swings are on the bottom row and only 10-15 % on top. The median rhythm reuse I read in two of them is 40-54 % of bars.
*Counter-example:* my first Normal had the right rhythm and four cuts per hand, so 59 % of swings repeated the cut from two swings before (human 25-50 %).

**M24. Move a whole bar off the beat, once.** *Human example:* 1f767 bar 96: after three bars of doubles on the beat, every double lands on the "and", then a fill returns to the beat. The number of notes does not change and
the bar still feels new. Median 4 % of bars in Expert+ and 3 % in Expert, up to 18-27 %. *When:* the music itself pushes or a loop needs one surprise, not as decoration.

**M25. Arcs carry held notes, one hand at a time.** v3 top Expert+ maps: about 6 arcs per 100 notes (3.9-12.8), typically one beat long, 73 % start alone, and the other hand plays at most one note meanwhile.
*Counter-example:* I had 1.5 per 100, nearly all in pairs on landings.

**S13. The outward low cut lives between straight ups.** R 3,0↘ (L 0,0↙) follows ↑ and returns to ↑. Straight after ↗ (L ↖) it twists the wrist about 90°. *Found by* `arms`: all 40 worst rolls in my first redraw of
Normal were this one pair; changing the neighbour to ↑ removed every one.

**S14. Crossed doubles are an Expert+ word.** Both hands cutting at once with the left hand right of the right hand: median 2 % of doubles in Expert+ (up to 25 %), 0 % in Expert and Hard (up to 12 % and 7 %), none in any Easy map.

**S15. On Easy, no hand cuts twice within half a second or so.** Easy's fastest same-hand gaps sit near 0.54 s (5th percentile, median map). The trap is the bar line: a pickup on 4.2 followed by the same hand on 1.0.
**S16. Never the same way twice in a hurry.** One hand cutting down, then down again within 0.3 s: none in at least 9 of 10 top maps, at every difficulty. The simulator calls it a timed reset, not a break, so it used to pass silently; two judges heard it as a hiccup at once. `stats` prints any case. After adding a note to a phrase, check the cut before it and the cut after it.
*Found by* `travel`: five of these in my first Easy, invisible in a bar-by-bar read.
**S17. No hooks: the hand must travel in the direction it cuts.** Measured, 35 Expert+ and 31 Hard maps, 2026-12-23. When the next note lies *behind* its own cut (a down cut above the last cut, an up cut
below it), the hand has to go past the note and come back. In the median top map 0 % of swings do that, 2 % at the 90th percentile. The intro its player rated 1.5 of 10 and called "not smooth" had 33 %, the whole old
map 30 %; the remade one has none. `check` lists them, `motion` shows them as little curls where a good passage shows long straight lines. *See:* `session.py data/topmaps/32693_*.zip motion 35-37`.
*The other ditch:* in the remade maps every single swing is a full-length one (mean 1.9 cells); only one top map in ten is that uniform, and about 9 % of human swings barely travel or stay on one height. A short return
is allowed where the music is small. Observation, not a target.
**S18. Never bring an arm back up empty.** Measured, 2026-12-23: in the median top map no hand ever cuts the same way twice in a row, from Expert+ to Easy; at the 90th percentile it is 0.7 % of swings in Expert+ and 36 % in Easy.
Repeated, it is stiff: the hands land from almost no height. SO TIRED bar 57 had three downs in a row as a "stomp"; judges kept calling it stiff, `motion` showed why, and one sway with the same rhythm was preferred ("slight", one judge). `check` lists them.

**M22. A lower difficulty is the same song, thinned and redrawn.** Measured, 90 human pairs of neighbouring difficulties. About 97 % of the moments cut in the lower map are also cut in the one above, at 0.80 (Expert from
Expert+), 0.77 (Hard), 0.67 (Normal) and 0.70 (Easy) of its notes. But only two thirds of those are cut by the same hand and a third in the same cell. So keep the rhythm that matters and choose the movement again.
*Counter-example:* deleting notes from the harder map leaves hands with broken paths.

**M48. Both arms swaying sideways *together* needs about 0.3 s per hand** (quarters in SO TIRED; 3bcb2 does it on 8ths at 104 BPM, 0.29 s, with one hand chasing the other: M54). →→ ←← →→ on quarters is the most remembered movement in my SO TIRED Expert+ (bars 77-78, named by several readers). The same sway on 8ths, set between straight down cuts, lost 0-2:
the left wrist gets no time to turn into →, and nothing in the music turned sideways there. Give it room, and a reason (a word, a held chord).

**M49. Check for bars you have already written.** Two bars that sit four apart look different in a packet that holds only one of them. I replaced a copy of bar 26 with what turned out to be an exact copy of bar 28, and two judges praised it.
Expert had two such pairs and Hard one bar three times. After any rewrite, compare the bar with its whole section, not just its neighbours. A deliberate return (M46) is fine; an accidental one is filler.

**S19. The inner low cell is not home (Expert+).** Measured, 35 top Expert+ maps, 2026-12-23. When one hand cuts low alone, top maps go out, inside and across: .23 / .31 / .41 in the middle map (inner .22-.56).
Mine went inside .64 of the time (`10↓` left, `20↓` right), out .16, across .20. That one habit explains why my arms cross half as often: a hand resting in its inner lane blocks the other. When one hand is low, the
other crosses in .37 of its cuts if the first is in its **outer** lane, .24 if it is itself across, .07 if it is inside. *What to do:* send the resting hand out (`00`, `30`) or across, and give the other the
middle. "Only cross while the other hand is high" is **refuted**: top maps cross .30 then, .22 when it is low. Below Expert+ the inner lane is normal (.48 Expert, .58 Hard, .60 Normal, .72 Easy).
*Human examples:* `session.py <zip of 1f8d6> view 33-40`, `39624 41-48`, `3bcb2 49-56`. A habit to notice, not a share to fill.

**M54. A groove moves the whole body one way, then the other.** Blind test 22, lost ("clean but generic"). Both hands cut the *same* way across the field, one an 8th or a 16th behind the other, then both come back:
`L10← R11← · R31→ L30→ · L10↖ R11↙`. Of neighbouring cuts by different hands, .12 go the same way across in the median top map (.04-.21), .27 in 3bcb2, the most of all 35. Use it where the song *grooves*
(funk, pop, a loose bass line), a figure of about six cuts, varied in the next bar, repeated, then dropped. *Human examples:* `session.py <zip of 3bcb2> motion 26-29`, `1f8d6 33-40`, `246e1`.
It worked in a rock verse too (SO TIRED 58 and 60, 8ths at 123 BPM, each hand a quarter apart): preferred "clear". What it needs: a small figure in the music that repeats, 0.3 s or more between one hand's cuts, a return, and a different ending.
**M55. When an instrument leaves, take notes away first; keep the doubles for its return.** The bass drops out in 3bcb2 bar 29: the human goes to one hand. I stomped four doubles there and the return had no weight left. (Not the same as drums dropping out under a loud lead: there the lead keeps playing, and so do you.)

**M56. A break is played in its own rhythm.** When the drums leave the pattern for one bar (21c3a bar 29), that bar's odd accents *are* the music. The human cut on them, 16ths and gaps included. I walked even 8ths through it with a nice
shape and lost the bar. In a break, write down the hits first, then find hands for them.

**M57. A chain is a blast.** Measured, 193 chains in the 13 top Expert+ maps whose format allows them; 7 use any, most under 1 per 100 notes, the two heavy-bass ones about 4. It is one cut with a tail: 0.018 s long, 5 links (5-9), the tail one or two
cells further *along the cut* (`↓` to the cell below, `↙` to the cell down-left). The same hand cuts again 0.4 s later (0.2 at the least); one in three has the other hand cutting with it. Use it for a short sharp sound that a plain note undersells: a bass
blast, a brass stab, a vocal shout. *Human examples:* `session.py <zip of 27e38> view 66-69`, `2b1bc`.
**M58. Beat in one arm, late answer in the other.** Blind test 25, first won "clear", then **lost "clear"** when judged again on a corrected packet: one judge felt the lurch, the next called it "a flam exercise" that says the same thing in the build and in the return. So use it for a bar or two where the late sound is really heard, not as the passage's only idea. When a sound follows the beat by a 16th every time (a swelling bass blast), give the beat to one arm and the answer to the other, both cutting the same way: "you feel the lurch
in your arms". The human used one-hand chains there and then locked both hands to the beat. When the figure returns, change something: the judge named my exact repeat (66 = 68) as my worst moment.

**M59. One hand owns the tune, the other holds the beat.** Blind test 26 (Blinding Lights hook), won "clear" with two judges (with 58 cuts against 40, so not on equal terms). Both maps traced nearly the same tune (24 of the human's 35 onsets are in my right hand, all five in bar 17). The human passed it between the hands, "so
neither hand owns the hook"; mine kept it in the right arm, height following pitch, over the left on 1 and 3, "so you feel tune against beat". The left gets busier where the bass changes. The human's way has one virtue to keep: it leaves the beat empty and plays
the hook's own gaps, so the rhythm everyone knows is all you play.

**M60. Thin the filler, keep the push.** To make a passage lighter, take out cuts on plain beats first and keep the syncopated hit that gives the groove its name. Blind test 27 (Hard): I did the opposite and the judge missed the push in four bars. **And do not open a hole on a backbeat with an arm idle.** SO TIRED Expert+ 47-55, thinned by taking one hand's down-up pair from a bar: lost "clear", because three of the holes sat on the snare and an arm waited a second "at full volume". The same thinning of 27 and 67, bars that repeat a fuller one, was called better than before: thin the *repeat*. A bare snare as such is normal (the best maps skip 6 % on Expert+, 13 % on Hard; `check` lists yours).
**M61. Density creeps up. Weigh the whole map against the difficulty now and then.** Measured, notes a second over a whole map, p10/50/90 of the top maps: Easy 1.1/1.5/2.4, Normal 1.6/2.3/3.5, Hard 2.4/3.2/4.5, Expert 3.0/4.1/5.5, Expert+ 3.8/5.3/7.0; notes in a median bar 3, 4, 6, 7, 9.
Between 115 and 135 BPM the 90th percentile is lower: Hard 3.4, Expert 5.0, Expert+ 6.3. After three days of judged edits all five SO TIRED maps sat near or above that line (Hard 3.9, Expert 5.1, Expert+ 6.0, where its player had asked for about 5). Every single
edit had won or been harmless; judges lean to the busier version, so the wins added up. Not a target to map to: a scale to stand on before you hand a map over, and a reason to ask for the *thinner* version of a passage as often as the fuller one.

**M62. When you thin, thin the arm that ticks, not the arm that answers.** SO TIRED Hard 42-49, from 66 cuts to 52: lost "clear".
Taking pairs out of the hand with the guitar replies stranded it for 2.5-3.5 beats while the other "plods alone" on every beat; the
judge would have cut the metronome hand instead. A waiting arm is no fault in itself (the median top Hard has 2.5 waits of 1.25 s or
more a minute, Expert+ 1): it is one when the riff goes on at full volume and nobody plays its answer. All three thinning tries (this,
Expert+ 47-55 and Expert 42-49) lost the passage AND the whole song to the fuller map, though the judges liked parts of the contrast (Expert+ 27 and
67; Hard 10-16, 51, 55, 68). So choose whole *bars* to lighten, and keep the phrase inside each of them complete. How far a map
should come down is still open: judges lean to the busier side (M51), and no player has compared them.

**M63. A light bar rests both arms together, and an ordinary bar is one line passed between the arms.** Measured in bars where the drums
stay loud, median of the top maps against my SO TIRED (2026-12-23):

| | cuts | share of cuts in doubles | longest hole | beats 1-4 covered |
|---|---|---|---|---|
| Hard, light bar | 3.8 | 0.15 (mine 0.44) | 1.9 beats (mine 1.1) | 0.55 (mine 0.88) |
| Hard, other bars | 6.6 | 0.28 (mine 0.61) | 1.1 | 0.84 (mine 0.98) |
| Expert, light bar | 4.6 | 0.22 | 1.75 beats | 0.65 |
| Expert, other bars | 8.1 | 0.29 (mine 0.55) | 1.0 | 0.87 |
| Expert+, light bar | 6.2 | 0.29 (mine 0.40) | 1.45 beats (mine 1.1) | 0.71 (mine 0.94) |
| Expert+, other bars | 10.7 | 0.46 (mine 0.49) | 0.8 | 0.91 |

So my extra density was doubles: both arms stomping every beat. Read `study.py 39624 4-9 --diff Expert` (left two, right two, or one arm for the
whole bar) and `study.py 2561d 34-39 --diff Expert` (a bar of `1.0 .. 3.2 4.0`, then a full one, then the light one again). To thin,
**turn doubles into singles handed from arm to arm by phrase, and let whole beats go by for both arms**; taking a pair out of one arm
leaves the other ticking alone, which lost three pairs out of three (M62). Keep the double for the hit you want felt.

**M64. Pair, answer, double.** The first lighter version to win: SO TIRED Hard 42-49, 56 cuts and 9 doubles against 60 and 13, "nearer clear" in the passage, slight in
the song. One arm plays a quick pair, the other answers with a pair, and a double closes the bar: "you can feel that phrase in your arms". The version it beat "keeps the
right hand ticking on nearly every beat and drops the left in wherever there is room", with doubles on beats 2, 3 and 4 "so none of them stands out". What made the
difference to my first try (same idea, 52 cuts, lost): a double on every arrival (section start, riff restart, phrase end), slants that reverse exactly, and no
bar emptied where the music does not drop. A lone cut on a loud downbeat still sags. The human original does the same (39624 Hard 16-23, see the control in CRITIC.md).
Confirmed twice more on Hard, at the same number of cuts: the chorus 25-32 (17 doubles against 24) won "clear", the first drop 9-16 (20 against 26) "slight". In a chorus, **set a bar
of slams beside a bar of 8ths traded between the arms** (39624 Hard 42-43 does exactly that) and swap the arms' roles when the idea returns. `check` now prints the share
of cuts in doubles: whole top maps 0.26-0.29 (Expert+ 0.35), 90th percentile about 0.45 (Expert+ 0.57); mine were 0.55 and no judge had ever named it.
**Where it does not apply: a role that already lasts.** On Expert the chorus won ("slight-to-clear", 26 doubles against 31), but the same treatment of 42-48 lost "clear" (76 cuts against 82). The old
bars gave the left the beat and the right the riff for four bars, then swapped them for two: "clear roles", a job "you can feel". Handing the line over every half bar has less intent than a role held
for a phrase (M59). So ask first who does what for the next four bars. Trade in pairs where the honest answer is "both arms, everything".

**M65. Hold one rhythm for the phrase; vary the arms, not the rhythm.** Blind test 28 (1fccd, Hard): the human plays 1, 1.2, 2.2, 3, 3.2 and a breath, five bars running, handing it from arm to arm and
moving the cells. The judge called it "a hummable riff" and my passage, with a new rhythm in every bar, "less settled". When the band repeats a figure, a player wants to learn it in one bar and
own it by the third. Change the rhythm when the music does (M26, M27: keep the shape, break it once). Measured, bars that repeat the exact rhythm of one of the two bars before: top maps p10/50/90 Hard .14/.31/.55,
Expert .11/.25/.46, Expert+ .05/.20/.44; SO TIRED .21, .12, .17: in range, on the restless side.

**M66. A stack is an accent for one arm.** Two blocks in line, one swing: `33.1.0 R20+21↓ snare`. Measured over 92 top maps (Hard to Expert+, 2,218 stacks against 64,342 single cuts): on a
beat .80 (singles .53), on one of the song's loudest-fifth drum hits .39 (.23), with the other hand .19 (.34), then a gap of .33 s (.24). Two thirds stand upright. A median top map puts 2 % of its
swings through one, a tenth of them 7 % or more. I had none, because no view showed them and the session tool replaced the second block without saying so; every accent I wrote was therefore a double, which is
one reason my doubles share is high (M64). Before writing a double, ask whether the hit belongs to both arms or to the arm that is already leading. Read `strokes.py read 28240 65-72`, `study.py 1f8d6 22-29`.
First test (SO TIRED Expert+ 48-51, one judge): one arm stomps the four beats with stacks on 1 and 3, the other plays the riff in one fixed rhythm (M65), and they swap after two bars. It beat the version with
traded cuts "clear", with fewer cuts (99 against 103): "the best music in either version". Lift straight up before a stack; a 60° turn into the heaviest hit was its worst moment.

**M68. One section, one motif: teach it, then make it grow.** A critic who watched the whole of SO TIRED being played gave it 6/10: "the map keeps inventing new bars when it should be building on its best ones". Bars 42-55 sit on one guitar
riff, and I had written fourteen different bars. Rewritten with one figure (1, 1.2, 2.1, 3, 3.2, 4.1): one arm alone over snares, the other arm, heavier snares, a stomp on every beat, then both arms together and a dead stop. Blind, with films:
7 against 5.5, "I know it by bar 43", "a payoff I saw coming". Find the bar the critics can already name and build the section from it. Limits it named: one rhythm for fourteen bars is about two too many, so change the ending every second bar,
and let every bar of the payoff be bigger than the last. Keep the drum arm in its own outer lane, or its block hides the riff's when it crosses.

**M69. Bigger is not both arms on everything.** For the last chorus of SO TIRED (74-76, 79-80) I brought back the slams of bar 9 and the opposing arms of bar 29 and ran them through every eighth. It lost to the older version, 7 against 7.5: "loud and
physical for a bar, then becomes a machine. The guitar changes and my arms don't." The one that won has a drummer arm on the pulse and a guitarist arm on the accents, which then trade. A callback works as one moment (a bar, a slam), not as a texture.
Weight belongs at the end: a slam with both arms, a lift and a last slam on the held notes beat one arm swooping alone.

**M70. The movement comes before the pitch.** Told to let the riff follow the guitar, I moved it up and to the outer lane while the notes were high. It lost, 6.5 against 7: "more wrist than shoulder". The older figure sweeps across the body and is worth more
than an exact height. Follow the pitch inside a movement that uses the whole arm, never instead of it. In the same round one arm sawing steady eighths for three bars lost to two arms trading phrases ("on autopilot"): a clear job still has to be fun.
What won: mirroring a returning bar (31 is 29 from the other side), and a slam with stacks into a hand-to-hand run that stops dead (32).

**M71. Pass the riff; don't slam it.** The project owner's 10/10 is Heavyweight, which ships with the game (`official.py heavyweight`, then `study.py heavyweight 27-33 --diff ExpertPlus`). I mapped its first drop blind and slammed both arms on nearly every snare. The real one has no two-handed hit in 27-28 and
31-32. One arm cuts two in a row, the other answers with one, and the line never stops: `LL R . LL R`. The snare on 2 and 4 is a **stack** by whichever arm the riff has reached, so the accent costs no flow. 16 % of its cuts sit in doubles (39 top maps: 16 / 41 / 57, so this is a style, at its light end), 12 % are stacks (median 2), and 25 % of
an arm's turns are two cuts long (median 14; ours 9). Doubles are kept for the drum fill that opens the drop (26), sung bars, and endings. It is not spotless: no parity break anywhere, but 13 % of its cuts turn the wrist 50° or more (whole top maps 3 / 9 / 17). A loved map spends some comfort on variety. **Applied to SO TIRED 74-76 and 79-80:** the old left arm sawed every eighth; the new version passes the riff with a stack on the snare. It won "clear" on the passage and "slight to clear" on the song with 86 cuts
against 96: "busier, not bigger" was said of the *old* one. One judge.

**M72. When a section returns, swap the hands exactly.** Heavyweight's second verse and drop (43-56) are its first (19-32) with left and right exchanged, cut for cut, and inside the intro each bar mirrors the one before (3, 4, 5). The player knows the song and still learns something new, and neither arm carries the map. Then the third time (58-62)
it grows: more notes, both arms on the guitar's run (60). `mirror a-b` after `copy`. Our maps retype a returning section from scratch, so nothing is recognised.

**M73. Leave the quiet part nearly empty.** After the second drop Heavyweight has 1, 2, 3, 6, 4, 7 cuts a bar for six bars (67-72), almost all long arcs handed from arm to arm, with the strings loud above them. The next build (74-77) is then 17 to 20 cuts a bar, the densest of the song, and feels it. We have never gone below about 5 in a quiet bar.

**M74. A drum fill can open the drop.** In bar 26 both arms cut four 16ths up and down in place, on the fill, then the map stops for a beat (one long arc and a wall across all lanes) before the groove starts on beat 3. The stop is the drop.

**M75. Every kind of section has its own texture, and keeps it.** Read from the whole of Heavyweight (Expert+). A listener could name the section from the hands alone:

| Section | Bars | What the arms do | Cuts a bar |
|---|---|---|---|
| Intro riff | 2-5 | pair and answer on the string riff, each bar the mirror of the last | 13 |
| Voice alone | 7, 9 | one arm on long arcs, the other two quick cuts | 7 |
| Groove | 10-17 | one rhythm for eight bars, a one-arm stack on every snare | 11-14 |
| Sung verse, no drums | 19-21 | both arms together on 8ths, wide, changing direction; the only place doubles are common | 11-13 |
| Voice over drums | 22-25 | back to one line passed between the arms, stacks return with the snare | 10-11 |
| Drop | 26-33 | the groove's idea, denser, no slams | 11-16 |
| Guitar takes over | 39-41 | flat sideways cuts and long arcs, arms crossing | 12-13 |
| Break | 67-72 | a few arcs handed over, nearly nothing else | 1-7 |
| Last build | 73-77 | pairs: two left, two right, two left, tightening | 11 to 20 |

Before writing, give each section of your song a line like these. If two neighbours have the same line, change one.

**M76. Hold the rhythm, change the arms.** Inside the groove the *when* hardly moves for eight bars (snare on 2 and 4, a pickup a 16th before the beat, the first 16th of the bar often empty) while the *who* and *where* change every bar. That is why it feels locked in and never repeats. Mine changed its rhythm every bar (SO TIRED 9-16: 15, 11, 14, 10, 11, 11, 14, 16 cuts), which reads as restless.

**M77. Quick pairs: one arm flicks down-up, the other answers.** For a guitar or synth that runs in 16ths over a kick and snare. Heavyweight's last build (74-77) does it, and tightens: `RR LL RR LL`. Write the fast pair **short, in one cell** (`10↓ 10↑`), then a big swing or a stack from the other arm. At 123 BPM a full-height pair
(122 ms) made both simulated players miss; in one cell most of the misses went. Start it downwards: "upward-first flicks are weak". SO TIRED 35-40 and its return at 81-82 both won ("clear", "slight to clear"), and the second judge named the return as a remembered idea. Limits: rest after each pair, never a whole bar of them at the place that should be biggest.

**M78. An easier difficulty keeps the idea and thins the line.** Heavyweight's cuts: Expert+ 1153, Expert 1047, Hard 679, Normal 445, Easy 336. Expert is nearly as busy as Expert+: it loses the stacks (12 % to 2 %) and the odd angles, not the riff. Hard plays the same line in 8ths, still passed between the arms (`L L R R`). Doubles stay
rare until Easy (15, 27, 26, 42 %), and up cuts start lower the easier it gets (top row 11, 1, 0, 0 %). Normal and Easy often skip beat 1 and land on the snare. My easier maps did the reverse: half their cuts were two-handed hits.

**M79. Passing the riff needs an accent, or it goes anonymous.** I thinned Expert to single 8ths handed between the arms, without stacks and with half the doubles. It was cleaner for the simulated players and lost twice, clearly: "I can't name what either hand is for". The version it lost to had both arms together at the starts of phrases. When you take the stacks out (M78), something else must carry the snare: a double at the phrase start, a held arc, a long travel. Trading alone is a texture, not an idea.

**M80. Give the song one big figure and bring it back.** In Expert+ the opening of the loud part (both arms down, up, swept across, up) now returns, varied or mirrored, at 13, 39, 69 and 76. A whole-song reader named it as the reason to replay the map; the groove between is what makes it land. Before you invent a bar for a returning section, ask which earlier bar it should remind the player of.

**M81. A quick pair needs a fixed slot.** Fast down-up flicks scattered over changing beats read as wrist taps. Put them in one place (the "and" of 1 and 3), keep it for two bars, then answer with the other arm.

**M82. At Normal the eighths belong in the run.** I replaced "both up, both down, then four alternating eighths" with even quarters and left three beats empty before a big bar. The old one won clearly: the returning run was what the reader recognised, and the empty beats at full loudness read as missing notes, not a breath. A breath needs the music to breathe too.

**M83. Two bars of quarter slams in a row go stiff.** After a bar of doubles, the figure should come back mixed: a double, one arm's down-up pair, a double (Hard, 73 into 74). Keep both arms going the same way on a landing; one up and one down on the accent reads as a slip at Hard.

**M84. Each arm is a pendulum; the offset between them makes the rhythm.** I mapped POP/STARS (built in, `official.py popstars`, 170 BPM) 40-49 blind, about 10 cuts a bar with one arm doing two eighths in a row. The real one has 7-8, and each arm swings once a beat and never faster. In 44-45 the left is on the beat and the right half a beat later: a full eighth-note stream, with two calm arms. In 42-43 both are on the beat, in 44 they part, in 46 they meet again: the *offset* is what changes from phrase to phrase, not the speed. Time between one arm's own swings in 41 top maps: median 350 ms. Quicker is for a moment. Before you add cuts, ask whether moving one arm half a beat gives the energy instead. **Limit:** it is a matter of milliseconds, not beats. At 170 BPM once a beat is 353 ms; at 123 BPM it is 488 ms, and there it sagged: SO TIRED 61-64 rewritten this way lost clearly to busier hands that followed the singer.

**M85. Opposed doubles are a movement, not an accent.** "Round, round" (POP/STARS 46-47) is a steering wheel: left cuts down-right while right cuts up-right, then they trade, six beats in a row. About a third of the doubles in top maps are opposed, and half of those come in runs of two or more. One alone on an accent reads as a slip (M83); held for a bar or two it is a dance. Start one when the words or the riff turn, and only there: put under a singer who repeats quick notes it read as a metronome (SO TIRED 63).

**M67. Walls are lights you can touch.** 89 % of the top Expert and Expert+ maps have walls, 41 % have bombs. My loader threw both away, so I had seen none and written none. 88 % of walls stand in the outer lanes, half
start exactly on a cut, and the median lasts 90 ms: scenery on the beat, not obstacles. They are often tied to moments that return: 1f913 uses a roll of paper-thin walls in a handful of its 138 bars, at the same kind of moment;
3dbbe one wall per beat, left, right, left, right, on its drops; 246e1 two walls on the riff's push, the second in an inner lane to lean away from. Bombs lie on the floor (78 %), almost never with a cut (1 %), often where nothing
follows for a beat. Write `walls 72.2.0 72.3.0 0` (a roll) and `wall 9.1.0 16ms 0` (a flash), keep them clear of your own cuts in that lane, and choose three or four moments in a song. Blind packets leave a human map's walls out.

**M50. A low cut between two slants is the slants' true opposite.** `01↖ 10↓ 01↖` twists the wrist 45° twice; `01↖ 10↘ 01↖` swings out and back. Keep the straight down for a two-hand slam or after a straight up. Top Expert+ maps reverse exactly on 53% of cuts (p10-p90 39-66%, passages of the same length); see "exact reversals" in `shape`. One judge preferred it in both pairs, slightly: "few players would notice blind". It is a comfort fix, not an idea.

**M51. Decide density on the whole song, never on a passage.** My second verse (SO TIRED 57-63) had 13 swings a bar, as many as the peak after it, though the first verse has 8. Nobody noticed in a dozen eight-bar pairs. Thinned to 9, it lost the passage "clear" and won the song "slight", from the same judge minutes apart: the busier bars are better bars, the lighter ones make a better song. Read `pace` before and after any change of density. The same kind of section gets a similar weight each time it comes back, and a peak needs something lower in front of it. Thin by letting one hand carry the lead and the other mark; a kick left empty in the middle of a line sounds like a missing note, not a rest.

**M52. A build adds notes; it does not reach further.** In 73 places where a song climbs over four bars, the best mappers add about 2.5 swings a bar between the first two bars and the last two, and they add in 82% of them (40% where the loudness is level). Reach, outer lanes and arcs barely move, doubles and top-row cuts only a little. Read `strokes.py read 246e1 1-5`: one lone cut a bar, then two, then both hands in 8ths as the band arrives. So a crescendo is one hand that keeps thickening while the other joins, not a louder-looking version of the same bar.
The other way to do it, in about one build in five, is to **take notes away just before the hit**: The Phoenix, `study.py 32693 69-70 --diff ExpertPlus`, hammers doubles for a bar, then holds one long sweep while the voice hangs alone. Use it once.

**M53. Hands do not trace the tune.** When the lead melody rises, the next same-way cut lands higher 52% of the time (55% in clear runs of four or more notes) against 50% by chance, over 22 top maps. A climbing line up the grid is a device for one moment you want seen, never a way to choose cells. The pitch reading is rough, so the true figure may be a little higher; it is not a rule either way.

## Lights

From 32 top maps with classic light events (`lightview.py`), measured, plus passages read in 1f913, 1f333, 32693, 47764 and 3dbbe.

**L1. Light the notes.** 90 % of lit moments fall on a note, and 85 % of note moments are lit (medians). The show and the hands play the same thing.
**L2. Usually one group at a time.** 62 % of lit moments use one group; all five together is 5 %. Keep "all" for the hits that deserve it.
**L3. Cut the light.** A light lasts about a third of a beat, then an "off" kills it. Most maps have 25-50 % off events. Lights left burning turn to mush.
**L4. One colour at a time, changed with the phrase.** Two colours at once in 9 % of lit moments. The colour changes about every beat in the median map, every 4 beats in calmer ones.
**L5. Runs chase.** In a 16th run each note lights the next group and the last one goes off. *Human example:* `lightview.py 1f333 188-190`.
**L6. A landing can be everything white, then dark.** *Human example:* `lightview.py 32693 62`: one white hit and nothing for the rest of the bar.
**L7. The show has valleys too.** Light density varies between 4-bar phrases by 0.31 of its mean (0.17-0.59), more than the notes do.

**M86. When the music comes back, the map comes back.** This is the largest gap yet found between my maps and the best ones. For every bar that sounds like an earlier one, `session.py ID returns` asks how the map answers. In 28 top maps the typical one answers 92 % of those bars with the same cuts, a mirror or the same rhythm, and the lowest 52 %. SO TIRED Expert+ answered **none of 27**: I wrote a new bar every time and had even taught `stats` to question identical bars. Each bar was fine and the sections could not be told apart. A whole-song reader of the version where the two-bar riff of 10-11 returns at 14, 74 and (mirrored) 79: "by 74 my arms know it, and the return lands as *this is the chorus*".
  - **How:** write the first statement with care, and make it a closed loop (each arm ends on the swing it needs to start again), so `copy a-b c [mirror]` just fits. Return it exact or mirrored; put the growth in the *last* bar of the return, not in the riff.
  - **Tested in five difficulties:** Hard, Expert, Normal and Easy with 58-61 = 10-13, and Expert+ with 61-64 = 29-32, each won against bars written new for the spot; three of them were judged again with the letters swapped and won again, by a smaller margin. When a passage feels blurry and will not come right, look first at which strong bars it repeats.
  - A mirror needs the opposite hand state at the join: right after a bar that ends with the arms swapped.
  - A breath belongs where the music breathes. Holding an arc through a riff that keeps playing (Expert+ 49 and 51) lost: "nothing sustains, so the arc is not holding a sound".

**M87. A return belongs to the instrument that led.** Bring the old hands back while the same instrument leads; where another one has taken over, give that bar to the new lead. Expert+ 61-64 repeats 29-32 in the music. As a full copy it won two passages and lost a whole song, the reader calling it "the guitar section's hands over a sung line". Split up, readers wanted the guitar's bars back in 61, 62 and 64, where the guitar leads, and a hand-to-hand run on the sung 16ths in 63, where the voice does. The same thing decided 70: a returning riff lost to both arms held up on one long word. `returns` names both leaders when they differ. **When in doubt, bring back the rhythm and not the cells:** two whole-song readers in a row called literal copies of 29-31 a paste, although passage judges had liked them; a top map (blind test 30) repeats its groove hit for hit in new cells. *Evidence: six judges on one song; the final 61-64 is not judged.*

**M88. End the four-bar phrase.** A figure that holds a section together still needs a full stop. Every whole-song reader named SO TIRED 42-51 as recognisable and too long: ten bars of one rhythm. Changing the figure, its hands or its height never cured it; letting the second half of every fourth bar break into the instrument's own run (seven 16ths, hand to hand, landing on the snare) did: preferred, "slight, leaning clear". Keep the run smaller than the section's real peak, here the full bar at 56. *Evidence: one judge, one song.*

**M89. Write sentences: a riff, an answer, the riff again, the answer on the other arm.** Four strong bars with four different rhythms read as "competent filler"; the same bars as A b A' b' read as a riff. Expert+ 25-28: 25 and 27 are the same two-arm hits in other lanes, 26 and 28 the same one-arm phrase led by the right and then the left, and 30 is that phrase once more. Won "clear" with both letter orders. Expert+ 66-68, written as call and answer in the rhythm of the song's best riff but in new cells, won with both orders too. The thinner answer bar (8-9 cuts against 13) also makes the next big bar land. *Evidence: four judges, one song.*

**M90. Build a showpiece as one shape: sweep, sweep, rise, hang, slam.** Where the drums drop out under a guitar, one arm flies across the body on an arc while the other plays the tune, then they trade; both arms go up together on the highest note, hang there, and fall through a stack each on the beat the drums return. Expert+ 33-34 won "clear" under both letters, and every reader named the hang and slam as the moment to replay. What failed on the way: arms rising one after the other, landing on single blocks (the build leaks away), a sideways arc end next to the other arm (crowded), a hold with nobody playing under it. *Read first:* Heavyweight 39-41, where one arm is thrown the full width on arcs while the other keeps cutting. Give the shape once more later in the song, smaller or changed. *It scales:* Expert and Hard won under both letters with fewer cuts under the arcs; Normal and Easy, with quarters and no stacks, won "clear" once each.

**M91. A fast run has to go somewhere.** Two arms rocking in the same lanes is only fast. Let the pair walk with the melody: plain downs and ups, one lane further every beat, to the wall at the lowest note and back as it climbs, then burst open. Expert+ 8 won under both letters ("the one to remember" against "pleasant, but forgettable"). Because each cut is a plain reversal, the speed stays clean. Open the run with a stack if its first note is the loudest.

**M92. Arcs belong in the loud bars too, and they travel.** My blind spot until 2026-12-24: my arcs sat in the quiet verse and went up or down in place. Heavyweight has one in most loud bars; they start off the beat, change lanes, and the other arm plays underneath. An arc is a flight path, not only a held note.

**M94. Cross the arms only when the other arm is out of the way.** The same crossing arc that won in the solo lost over a riff (Expert+ 46-48): the flying arm arrived where the riff's next cut landed, and both films showed the sabers meeting. In 33 the other arm waits high and still. To make a second phrase grow over a riff, give the free arm a counter-line on the outside instead (every beat, stack on the snare): that won under both letters, slightly.

**M95. At speed, let both arms do one simple thing together.** Perfect Army (212 BPM, 70-71): both arms sway as one, down-left, up-right, on every 16th for two beats, plain reversals only; Heavyweight opens its drop the same way (M74). For the answer the arms work against each other, one down as the other goes up (scissors), on every kick. I split everything between the arms and never wrote either. Use the unison burst for a fill or the last beat before a hit, two to eight cuts, never as the ground of a section. *Evidence: two human maps; and Expert+ 72, where both arms roll the snare fill (four 16ths, then a hit) instead of alternating: won under both letters, and a whole-song reader called it the strongest moment in the map.* After a roll at 120 ms there is no time to wind up: land on single blocks, not stacks. Let the roll travel a lane.

**M96. When a groove runs too long, change who does what, not the rhythm's density.** Expert+ 42-55 repeats one syncopated figure; every reader called it long. More notes under it (46-47) won only slightly. What won under both letters: for two bars one arm plays four eighths, ends with its own stack on the snare and lifts into a held arc, while the other, which was holding, takes over; the last hand-over lands with both arms. The first draft left the snares empty and was undecided. So: hold and pick, **and** keep the backbeat. The same two bars, scaled down, then won clearly under both letters in Expert (stacks) and slight-to-clear in Hard (plain blocks, one double stack as the pay-off).

**M97. A fast run breathes and lands.** Where the lead plays running 16ths, write five alternating cuts (each arm swings only eighths, corner to corner, about 245 ms), then a hole of a 16th or more, then the next run starting on the other hand; end the last one on a stack or a double on the snare, and lift. The next time the bar comes, swap which hand starts. It is fast to watch and easy to swing. *Evidence:* the human chorus of Rather Be (sealed note `docs/blind/28052.md`) is built from these runs but never lands them, and two readers said the chorus does not arrive; my chorus had the landings and no runs. Runs **with** landings beat my own first draft under both letters, clear and clear, and the same idea in Expert+ 75 and 80 won under both letters. *Watch:* do not start such a run in a quiet break, and do not cut over a held note just to keep it going (80.1.1).

**M98. A complaint about the whole song is not an instruction for the bar.** Two readers of the whole map said the same: the groove of 42-53 loops, strip it back; the hook must be bigger each time. I did both literally. Bars 50-51 as four slow opposed wheels lost, clearly: "pretty but empty", because the guitar never thins there. Bars 79-80 with both arms on every snare lost: "generic beat-following", and the same slam a bar later is not a peak. What did win against the same complaints: hold and pick (46-47) and the run into the slam (75, 80), which **keep the riff audible** and change who plays it or add what the guitar really does. So: take the place and the feeling from a whole-song read; take the notes from the music. *Growth* means one new thing the song has, not both arms on everything.

**M99. Growth is optional; a mirrored return is enough. Two hands at once is an accent, not a texture.** Heavyweight's second drop (50-57) is its first (26-33) with the arms exchanged, almost rhythm for rhythm, and nothing added. And in its loud bars 19 % of swings sit in doubles, against 44 % in my SO TIRED Expert+: the arms interlock and meet only for events. *Tried twice, lost twice:* the riff in one arm with snare stacks and echoes a 16th later in the other (52-55 split, 48-51 lost under both letters): "its hands keep interrupting each other a 16th apart, so it feels fidgety", up-stacks weigh less than down-stacks, and it took the heavy beat out of a loud section. Heavyweight's 16ths are 168 ms, SO TIRED's 122: an echo one 16th behind is a flam here and a groove there. **At 120 BPM and up interlock in eighths, or in runs that land (M97); keep the echo a 16th behind for slower songs.** The last sentence is a guess that fits three results, not a finding. *Counter-example to the title:* in the chorus of WA DA DA (`docs/blind/1fa48.md`, 126 BPM, kick on every beat) nearly every cut is a double, on plain quarters with a sway: in a dance chorus both arms together **are** the texture. One of two readers preferred it clearly to my busier one.

**M100. Keep the lift, the hang and the slam ready: it is the strongest moment I write.** Expert+ 33-34, Expert, Hard, and WA DA DA 35-36 on a song never opened before: every reader named it the best moment, also the ones who preferred the other map. It needs a held or shouted note to lift on, half a beat of air, and a downbeat to land on. Once per section at most: a second one a bar later stopped being a peak (Expert+ 80). *At the end of the last chorus* (84-85: slam, short run, both arms roll the snare fill, lift, hang in the silence, slam) it won under both letters on Expert+ and on Expert, all four clear: "a real chorus ending". Dark lights in the gap, white on both hits.
**M101. The hand that cuts a 16th before a double must come from the double's opposite corner.** "wa-da-DA": first draft twisted that wrist 80 degrees in 119 ms. Choose the pickup cell from where the double ends, not the other way round. `check` lists these as fast swings that are not plain reversals.

**M102. To thin out doubles, give each arm a job instead of deleting or shifting cuts.** One arm plays the riff in eighths, the other lifts and stomps the snares (stacks on Expert, single blocks on Hard); trade after one or two bars. Expert 50 (four plain quarter doubles before) and Hard 35-38 (shuffled alternation before) won under both letters, all four votes clear. Echoes a 16th behind the other arm had lost twice on Expert+ (M99). Expert 74-75 and Expert 9-16 (hook with a stomp, an answer and a lifted stack, then mirrored) also won under both letters, clear each time. On Hard 9-16 the same hook in single blocks was a **split** (each reader took the version called B): without stacks and with one rhythm four times it lost its point. The readers' test: can you name what each arm is for? Watch for: the second half of the bar repeating the first (move one low cut inward), and the arm that waited starting with a long reach.

**M103. Over a fast beat, open up when the voice holds: both arms sway on the quarters.** Full Moon Full Life (193 BPM, 46-47): the human stops trading eighths and swings both arms side to side for six quarters over the big sung notes; a reader who preferred my map still called it the best idea in either. My own draft with a sway there (down, up-right, down-left, up-right, then right, left, right, and back into singles) beat my trades under both letters, clear, with exactly as many swings. Speed was never the trouble: "very clean, but by bar 46 I'm on autopilot". A stream of alternating eighths needs a bigger, slower body move every four to eight bars. Same count, bigger motion. The way back into singles needs a short first cut, not a reach.

**M104. Once a phrase, change the axis.** My drafts win on order and get called "safe"; the human maps lose and still own the best single moment. In three blind tests in a row that moment was both arms doing what the rest of the map does not: swaying together (Full Moon Full Life 46-47), sweeping sideways (Spooky Scary Skeletons 18.3-18.4). The bars that stand out most from their own map, over 30 top maps, come in three kinds: **sideways cuts** (39624 bars 8 and 94, 27e38 61, 1fe6d 11 and 42, 2561d 6), **scissors**, one arm up as the other goes down for a bar (21d5b 143 and 175, 2561d 60), and **a hand cutting in the far lane** (1fe6d 11 and 95, 2ab5b 10). `agent_mapper/surprises.py` lists them. *Tested:* when bar 20 of my draft brought bar 16 back, ending it with both arms right on the crash and left on the next beat won under both letters (slight, slight): "the one move I'd remember". Expert+ 51 (the fourth bar of a groove, sweep right on 3 and back) also won under both letters, slight, where four busier rewrites of the same groove had lost; both readers wanted the riff back right after the sweep. Put it on two real accents, at the end of a return, not in the middle of a groove; leave the eighth between the two sweeps empty; no more than one such bar in eight. *Two limits, both found the same day.* A same-hand left-right a 16th apart (114 ms) is a cramped flick, both readers of test 36 named it my worst moment: sideways cuts need an eighth each (`check` now lists them). And scissors are not a surprise by themselves: replacing a two-arm sweep with plain up-down pistons in fixed lanes (Expert+ 53) lost under both letters ("filler", and the arrival lost its right hand). Keep both arms on the arrival and let the arms travel.

**M105. Every wrist roll needs a reason; no rolls at all is a piston.** A roll = the next cut is not the true opposite of the last one (down, then up-left). In the slow blind test (A Thousand Miles, 95 BPM) my draft had 18 rolls over 45°, the human's 3. I retyped it with true opposites only, same rhythm, same stacks: it **lost under both letters** (slight, clear). "The left arm is a piston"; doubles with one straight and one slanted cut looked "lopsided". What the readers wanted kept: both arms flaring outward on a stressed word (01↖ with 31↗), a low cut that sweeps across before it, straight lifts on the long notes. What they wanted gone: a slant right before a big stack (45.1.2, the worst moment for both readers of the test: wind up with a plain down under the lift), and slants on ordinary beats. *So:* straight and true opposites are the default line; roll to open up on an accent, to cross, or to come back; never roll into the biggest hit; the two arms of a double match. *Doubt:* these readers judge on paper and like variety. A player who found an early intro of mine rough named exactly this, slants that did not answer the swing before them. When in doubt, and always when fast, take the true opposite.

**M106. In a slow song, let one arm hold the voice.** At 95 BPM one arm carries the sung note as an arc, the other plays kick and snare under it, both fall together on the stressed word, and the arms trade when the figure returns. The best word gets the one big shape: "walk a thousand" stepped across the grid from left to right, an eighth a step, then both arms up through stacks on "miles", held for a beat. Both readers called it the best moment in either map; the human had one ordinary down cut there. Won 2-0 (`docs/blind/23571.md`).

**M107. Find where the riff stops, and stop with it.** Expert+ 42-55 was called a loop by nearly every reader, and rewrites of its *notes* kept losing. The guitar row had the answer: bar 42 is full, bar 43 ends on 3&, the rest is drums only; 44-45 the same. The arms had pumped straight through both gaps. Now the arm that has the riff plays its last hit, holds an arc through the silence and is released on the next downbeat, while the other arm takes the snare alone. Won under both letters (slight; slight to clear) with **fewer** cuts: "a question, a held breath and an answer". *So:* before writing a riff, mark its last hit and its rest in every bar; a rest in the lead is a place to hold, not to fill.

**M108. When the drums drop out, the lead is naked: play it.** Expert+ 33-34 had graceful sweeps and arcs over a guitar in constant 16ths. A fresh reader named it at once: "the lead is ignored in its clearest spot", the same mistake as the skipped shred in the first map. Now one arm plays the figure and rises on every high note (1, 1&, 2e, 3, 4, 4&) while the other holds the bass in one long arc; they swap in the next bar; the holding arm stays up until both slam when the drums return. Won under both letters (slight to clear; clear). *So:* sweeps and hangs are for places where the lead itself rests or holds. *The counter-test:* on the highest guitar note of the song (Expert+ 88) both arms lifted and hung in arcs while the guitar ran on underneath. It lost under both letters: "it feels like playing the solo" against "it makes me pose through it". The peak of a run is a stack inside the run, not a stop.

**M109. The last chorus grows by a new answer, not by more weight.** Readers said for days that Expert+ 74-80 repeats the first chorus. Versions with more doubles kept losing. What won, under both letters and clear both times, has the **same number of cuts** (103 and 103): the hook returns untouched in 74 and 79, and its answer is new. In 75 both arms rise together, scoop low to the left on 3, throw up through stacks on 4, hang over the barline and slam through stacks on 76.1; 80 mirrors it to the right. "Two arms loading, hanging and slamming together"; the old one "never lets go". *How:* leave the hook alone so the player knows where they are; change the second half; give the arms a full eighth to swing into the scoop (a 16th across two rows was too tight, rebuilt before judging); throw from the lane under the stack, not from across the grid. *On Expert* (75-76) the same shape also won under both letters (clear; slight to clear) with two cuts fewer; there the scoop was too much wrist, so it is two straight downs.

**M110. When the tune travels, the body travels with it.** The last guitar bar of Expert+ (88) climbs to the highest note of the song and falls. The run kept each arm at home and "treads water as the guitar descends". The same cuts on the same 16ths, moved, won under both letters (slight, slight): both arms hug the left on the climb, the peak is a stack at the far right, then the pairs walk back left as the notes fall. "It swings my body with the guitar; the other only keeps my hands busy." *How:* read the pitches of the run first and write where it rises, peaks and falls; move **both** arms by a lane per pair; one leap only, at the peak; open the arms again before the slam. Keep an up cut out of the middle columns in front of the other arm. *On Expert* (88) the same shape at half the speed won under both letters as well (clear on the bar; slight). Never start the climb where the other saber has just finished: both readers saw a clash coming.

**M111. A running movement has to land.** Expert+ 29 and 31 were seven eighths of both arms swapping up and down: comfortable, "but nothing peaks", "cardio". Keeping the first four and landing on beat 3 as one opposed pair of stacks (one arm slams down, the other throws up), a rest while the guitar holds its note, then two pickups, won under both letters (clear, slight) with two cuts fewer. 31 answers with the arms exchanged, so the two bars rhyme. *How:* find the held note inside the run and stop there; the rest gives the hit its weight; light it with one flash and then dark. *Cost:* the next downbeat slam is a little less of a surprise. *Order of work:* before inventing a new figure for a flat bar, ask where the present one should land (M111) or travel (M110): M109-M111 won under both letters the same day that three new figures lost or tied.

**M93. Light the shape, not the notes.** The laser on the side of the flying arm stays on for as long as the arc lasts, the other side pulses with its arm, both fade to black in the hang, everything fires on the slam. (Typed for Expert+, Expert and Hard; not judged, nobody has seen it in the game.)
