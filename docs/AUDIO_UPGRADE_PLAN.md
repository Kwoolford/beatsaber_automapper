# Audio upgrade: know every sound in the song, and its role, before mapping

**Status 2026-12-24, 19:25 EST: steps 1-3 and 5 have a first working version (`hear.py`, `sounds.py`, `voices.py`); nothing was installed.**

| Test | Old | New |
|---|---|---|
| Telling 16ths with a human cut from those without, 12 Expert+ maps (0.5 = coin flip; plain mix 0.80) | 0.75 | 0.88 |
| Picking the voice human mappers follow, 35 songs, each left out of the learning | 43 % (loudest) | 66 % |
| Section borders on four known songs | - | 20 of 21, 1-2 extra |
| The lead on four known songs (settings were chosen on these) | - | 16 of 20 |
| Bar grid that does not fit, 16 real songs with a 0.2 % tempo error | never noticed | 16 of 16, no false alarm |

**Still weak:** fast legato notes over a pad (58 % found), sounds that swell in, held tunes under busy parts (flagged as a doubt), rhythm words too fussy when a player is loose, sections one bar out when a break starts inside a bar.
**Not done:** stereo at 44.1 kHz, a second separator for confidence, a learned beat tracker, a listening model, real multitracks as known answers, the owner's reading of a role map.

Planned earlier the same day. The owner, after playing v3 TEST:
> "You need a gigantic upgrade on audio processing in general. Whatever is currently being used is not working and we need much more detail with a clear way to translate that to each part of a song."
>
> "if we seriously need to hard code this much for guitar we should scrap this entire project. You should be able to have detailed drill downable information into each sound and instrument in the song and plan out ahead of time its role and if its the lead in any section"

## The rule for this whole piece of work
**No code, threshold or mapping rule may name an instrument.** A guitar, a synth, a voice, a kick and a sound with no name go through the same steps and get the same description. If a fix only helps the guitar in one song, it is the wrong fix. SO TIRED is a test case, never the design.

## What is wrong today
| Today | Failure |
|---|---|
| 12 fixed stems, mono 22 kHz | Two parts in one stem are one lump; a sound without a stem has no home; stereo is thrown away; quiet stems hold copies of loud ones |
| Each stem has its own tricks (drum typing, a note model, a gap filler, a strike detector) | Four partial answers that disagree, patched song by song |
| Strikes are marks on a 16th grid above one cut-off | Weak and strong look alike; real timing, length and rate are gone |
| "Leads" = loudest stem in the bar | Loud is not what a listener follows; decided bar by bar, so there is no plan |

Measured on SO TIRED: drum strikes keep to the 123 BPM grid all song (spread 2-3 ms); strong strikes of the leading stem spread 7-55 ms by section. The grid is right. What varies is the playing, or our detection of it: the new chain must be able to say which.

## The model: four levels, each opens into the next
**Song → section → voice → sound.** A *voice* is one stream of sounds a listener would call one thing ("the low chugging part", "the singer", "the bell"). Voices are **found** by what belongs together (timbre, register, stereo place, rhythm), not taken from a list of instruments. A name is a label added at the end.

1. **Sound: one record, the same fields for everything.** Exact time; length and how it fades; strength against its own voice and against the full mix; pitch or none, and its movement; brightness and noisiness; stereo place; **how audible it is in the full mix**; **confidence** (how many independent methods agree).
2. **Voice, per section.** How fast it plays on each beat and where that changes; accents; held or short; rests; its repeating figure and each variation; its own timing habit against the beat. All derived from the records, no per-instrument logic.
3. **Section.** Which voices play, enter, leave, answer each other or move together, and the energy.
4. **Song.** The role map, below.

### Drill down
One command, any depth, the same view for any voice:
```
hear SONG                      the role map: sections across, voices down
hear SONG 0:23-0:31            that section: every voice, its role and its pattern in words
hear SONG 0:23-0:31 VOICE      every sound of that voice, with a picture
hear SONG 0:24.98              everything sounding at that instant, and how sure we are
```

### The role map, made before any note
For every voice in every section: **lead, answer, drive, support, or background**, with the reason and the confidence. Several cues vote: how audible it is, how much it moves, how new it is, whether it returns as the song's theme, what is left if you take it away. Loudness is only one of them.
The map shows at a glance who leads where, when the lead is handed over, and what the song builds to. The mapper corrects it, the user can correct it, and it is then **the plan**.

## From role to map
Works on roles and properties, so it holds for any instrument and any song. These are defaults; the user's wish changes them.
| In the music | In the map |
|---|---|
| lead | gets the notes first, in one hand or passed with a reason |
| answer | the other hand, or a change of place |
| drive | a steady simple pulse, only as much as leaves the lead clear |
| support, background | lights, or nothing |
| the lead's rate changes | the swings change at that very sound |
| accent | bigger: a wider swing, a stack, both hands |
| long sound | an arc, or space |
| pitch or energy rises, falls | the cuts climb, fall |
| the same figure returns | the same movement returns |
| rest; a sound nobody hears | no note |

Each note carries the id of the sound it plays, so any note can be asked "why are you here?" and answer with sound, voice and role.

## Proof before mapping
- **Known answers:** songs of many styles where the parts are known (multitracks, rendered MIDI). Report sounds found, false ones and timing error **for every kind of voice**, old chain beside new. A gain for one kind that costs another is not a gain.
- **Roles:** on human top maps in different styles, do the notes follow the voice we call lead? Where they do not, read why.
- **At least four unlike songs from day one** (electronic, sung pop, metal, orchestral or odd), so nothing gets fitted to SO TIRED.
- **The owner reads a role map** and says where it is wrong. That costs a minute, not a playtest.
- **Stop test:** if general methods cannot describe the plain passage at 0:23-0:31 of SO TIRED without special cases, say so plainly and rethink the approach. Do not patch.
This tests the ears. Maps are still judged by feel.

## Building blocks to try (licence, weights and quality NOT checked)
General ones only. Each must beat what it replaces on the proof above.
- **Taking a mix apart:** a second separator beside DeFormer, so agreement gives confidence (BS-Rofo-SW is a community checkpoint used in arXiv 2602.09042).
- **Beats and bars:** Beat This! (CPJKU, ISMIR 2024; MIT according to mirrors).
- **What belongs together:** general audio embeddings, to group sounds into voices.
- **A second listener:** a music-capable audio model (Music Flamingo; Audio Flamingo Next, arXiv 2604.10905), asked open questions about a clip. A hint to check, never a fact.
Third-party packages need the owner's yes; downloads follow the private-download rule; no pickled weights without `weights_only=True`. Disk: 114 GB free.

## Order of work
1. The sound record and the drill-down on the stems we have, in stereo at 44.1 kHz, no installs. Four songs.
2. The known-answer set; score the old chain, then the new one.
3. Voices and patterns; then the role map. **Show the owner the role map of SO TIRED before any mapping.**
4. Building blocks one at a time, each against the score.
5. The kit starts from the role map; `focus`, `leadline` and the per-stem tricks are retired, not kept beside it.
6. Retype 0:23-0:31 and 0:45-0:55 from the role map. He plays them. Then the rest.
