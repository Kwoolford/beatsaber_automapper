# Blind test 1: The Phoenix (32693), Expert+, bars 35-42 (first chorus)

Written before opening the human map's notes. Known beforehand: only totals over all 40 top maps (rows, lanes, rotation), which include this one.
The sealed notes stay local (this repo holds no maps). SHA-256 of the sealed file: `e92ed568e4189ca68a54dcb038c455bed68f2dcbb0a17b4abe3bd734c88ba472`

## What I hear in the score
The voice leads by about 8 dB. Drums are four on the floor: kick on every beat, snare with it on 2 and 4, hat or crash on the offbeats. Bass and guitar fill 8ths.
Bar 35 is two band stabs, then the band drops out under "young"; bar 36 is the landing.

## Decisions and why
1. **Right hand sings, left hand drums.** The voice is the hook. Left takes the backbeat because that is the steadiest thing under it.
2. **8th notes, almost no 16ths.** The voice moves in 8ths. The one 16th pickup (40.2.3) is a snare I can see in the score.
3. **Down cuts low, up cuts high, straight cuts.** Rule S1. Diagonals only where the voice jumps to its highest note (37.3.2, 42.4.3), always down-left to up-right.
4. **Doubles on the stabs, snares and accents, both hands in the same direction.** I avoided one hand up while the other goes down.
5. **Bar 35 plays the stabs as one big down and one big up,** then leaves only the voice until the snare pickup.
6. **Bar 38 climbs:** the voice rises, so the up cuts move from the middle to the top row.
7. **Bar 39 is a breath:** the voice holds, so the hands trade single notes.

## What I expect the human to do differently (guesses)
- More notes than mine, probably 16th bursts on fills I left alone.
- More use of the middle lanes for down cuts, and more side-to-side movement.
- Possibly drums as the main line, with the voice only on accents.

## Weakest points, by my own judgement
The right hand sits in the same two places for most of bars 36-41, so it may feel repetitive. The left hand never leads.

## My own check before sealing
61 swings: mean roll L 23°, R 20°, none over 45°. `intent` says two notes name a voice attack that is not there (35.3.0, 35.4.2). Every bar leaves 5-8 voice attacks unanswered, mostly off-beat 16ths the transcriber is unsure of. The arm-path picture shows the hands reusing the same two or three strokes.

---
# After opening the human map (sealed version: commit f230362)

**Score of my version against it: smooth, but dull.** Bars 35-40: 61 swings of mine, 57 human. Same rhythm grid (8ths, no 16ths), so rhythm choice was fine. The shapes were not.

| My assumption | What the human did | Verdict |
|---|---|---|
| Right sings, left drums, all the way | No fixed roles. The right hand carries more of the voice in bar 36, then both share it | Too rigid |
| Doubles always go the same way | One hand up while the other goes down in bars 38, 39 and 42 | **Wrong** (42 % of human doubles) |
| Bar 35: two stabs = down, then up, both hands | One hand sweeps flat across the whole track, left then right, with an arc. The other hand waits, then takes "young" | Human far better: the two hits become one big gesture |
| Straight cuts, one lane per hand | Down cuts often cross the centre (left hand at lane 2 ↘, right hand at lane 1 ↙) | **Missed a basic tool** |
| Held voice = fewer notes | Held voice = arcs across 2-4 beats (bars 38, 40-42) | Missed arcs |
| 36.1 landing = both hands straight down | Both hands cut up-left together, so the whole body swings, then both come back down-right | Human better |
| Zero wrist rolls | 14 rolls over 45°, mostly where the hand has half a beat or more, or across an arc | Zero is not the goal |

My guesses beforehand: "more notes, 16th bursts" was wrong. "More middle lanes and sideways movement" was right.

