# Method and results

All data was public. Only joint numbers were read, no video. Account names were used only to score matches. Nobody was looked up,
and no dataset or account is named here. The scripts that match datasets across accounts are left out on purpose.

## 1. Does the set of ranges act as an ID?

The pass marks were written down before the bulk data was read: at least 30% of same-account pairs match, at most 0.1% of
different-account pairs match. 1,754 datasets were read (one more failed to download), of which 1,572 are single-arm
recordings from 450 accounts.

| Source | Same account | Different accounts |
|---|---|---|
| Follower arm, 3 or more joints (238 datasets, 74 accounts) | 1,174 of 2,093 (56%) | 3 of 26,099 (0.011%) |
| Leader arm, 3 or more joints (239 datasets) | 1,202 of 2,093 (57%) | 5 of 26,336 (0.019%) |
| Grippers only (1,145 datasets, 370 accounts) | 2,448 of 4,482 (55%) | 136 of 650,429 (0.021%) |
| Trained models only, 3 or more joints | 174 of 365 (48%) | 2 of 49,365 (0.004%) |

- 56% is not a recognition rate. One account can own several arms or recalibrate, and we had no ground truth about physical arms.
- All three follower matches between different accounts involve one account shared by many people, so they may be correct matches.
- One episode was enough to recover 124 of 125 joints in 25 datasets. The first 150 frames gave 82 of 125.
- During the model analysis we found that data in degrees imitates a range of 2275 and caused about 1% false matches.
  It is excluded, and the table shows the numbers after that fix.
- The `model` command flags 590 of 627 public models with six joints in percent units. Many of these come from the same accounts.

## 2. Can it be removed?

Pass mark, set in advance: at most 2% of joints recovered by any attack.

Three attacks were used. All look for the range whose spacing stands out most, and count only if the exact range comes back:
on all frames, on the distinct values, and on averages of the frames in which the arm stands still.

An earlier version of the attack gave slightly different counts for the weaker methods (rounding 14, Gaussian noise 6, of 125) and
1 of 125 for the secret offset, about what 27 tries per joint produce by chance. The README shows the script in this repository.

**Correction.** Our first test used a weaker attack and concluded that Gaussian noise or rounding to 0.1 was enough. Both conclusions were wrong.

**Short ranges.** A fixed offset of 0.1 is too small when a joint has very few steps. On real motion re-quantised to 353
steps, 13 of 142 joints came back. The tool now uses half a step when that is larger than 0.1, which gave 0 of 142, and 0 of 143
at each of 503, 701, 907, 1103 and 2003 steps. None of the 24 test datasets has a range below 1000, so normal data is cleaned exactly as before.
The cost to training of the larger offset was not measured.

## 3. Does it hurt training?

Pass marks, set in advance: offline error up by at most 2%, and a 95% interval that excludes a success drop of more than 10 points.

- **Offline.** A small network predicts the next 16 actions on 16 real-arm datasets, two runs each, trained on original or
  cleaned data and always tested on original data. Error changed by +0.52% [0.13, 1.10], worst dataset +4.27%. Two runs on the
  same data differ by 6.45% on average. Doubling the offset to 0.2 gave +2.11% [1.24, 3.16] and failed, so the tool uses 0.1.
- **Simulation.** PushT with a flow-matching policy that sees positions, not images. Agent positions and actions were cleaned, the
  object's position was not. Success 26.9% against 26.5%, difference -0.4 points [-7.6, +6.3]; mean score 0.887 against 0.886.
  Five models per condition: three were planned, and two were added after we saw that the interval was too wide.

Not tested: a real arm, camera-based policies, long tasks.

## 4. What is left after cleaning?

Comparing only the smallest and largest value of each joint, with false matches held below 0.1%, still linked 2.8% of same-account pairs
in percent units and 14.7% in degree units. Resting pose is a real, weaker clue that this tool does not remove.
