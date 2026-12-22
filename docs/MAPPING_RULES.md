# Mapping rules

What makes a map smooth and musical, learned from the top human maps. Each rule says where it came from and how sure it is.
Rules guide choices; they are not gates or targets to hit. "Measured" = counted over the 40 maps in `data/topmaps` (131 difficulties)
with the BeatLeader analyzer (`agent_mapper/swingdump`). Rules from the blind tests get a human example and a counter-example.

## Smoothness (how the arm moves)

**S1. Down cuts sit low, up cuts sit high; the arm travels with the swing.** Measured.
Human down cuts are in the bottom row 97 / 93 / 83 % of the time (Normal / Hard / Expert+). Human up cuts are in the middle outside cell
48 / 47 / 36 % and the top row 29 / 30 / 47 %, only 18 / 20 / 14 % in the bottom row. About three quarters of human row moves are low-down
to high-up or back. Expert+ favours the full-height swing (bottom to top row).
*Counter-example:* the first SO TIRED ROCK set put 96 / 67 / 52 % of up cuts in the bottom row, so the hand had to drop before every up cut.

**S2. The next cut reverses the last one.** Measured. Mean wrist rotation between swings is 24° in human Expert+ (p10-p90 18-30°), and
swings that roll more than 50° are 9 % (3-17 %). The first SO TIRED Expert+ had 47° and 35 %.
*Counter-example:* its bar 4, left hand up-left then straight down. The true opposite of up-left is down-right.

**S3. Straight cuts in the outside lanes are not free.** Measured (the analyzer's model of real players' swings). A straight up cut in the
bottom outside corner followed by a straight down in the middle outside cell rolls the wrist about 80°, although the arrows are opposites.

**S4. Lane 1 is open to the right hand (lane 2 to the left) for down cuts.** Measured: 33 % of Expert+ down cuts. The two centre middle-row
cells stay almost empty (0-2 %), because they block the view.

## Music (what the notes play)

From Kyle's review of the first set; the blind tests will confirm, sharpen or correct these.

**M1. Every note names the sound it plays.** No sound, no note.
**M2. The lead hand plays the lead instrument, and climbs when the line climbs or builds.** The other hand plays what supports it.
**M3. A solo is a showcase, never a rest.** When the drums stop, the bar's loudness falls. Read the `★ SOLO` mark, not the loudness.
