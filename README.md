# robot-id-check

**Published robot arm data can contain a hidden device ID. This tool finds it and removes it.**

Low-cost robot arms such as the SO-100 and SO-101 are calibrated by hand: you push every joint to both ends, and the software
stores the range as a whole number, for example 2369 servo steps. LeRobot then divides each joint reading by that number.
The division leaves a trace. Neighbouring values in the published data are exactly 1/2369 of the scale apart, so anyone can
read the number back, without looking at any video.

One arm has several such numbers, and together they work much like a browser cookie. Two datasets with the same set were very
likely recorded with the same calibrated arm, even when they were uploaded under different names. A trained model can carry
the same numbers in its saved normalisation file, even if its training data is private.

Smartphones had a similar problem: [SensorID](https://sensorid.cl.cam.ac.uk/) (IEEE S&P 2019) recovered factory calibration
from motion sensors, and Apple fixed it in iOS 12.2.

## Use

```
pip install .
robot-id-check check  my_dataset              # which joints reveal a calibration range
robot-id-check clean  my_dataset  my_clean    # writes a new folder, the original is not changed
robot-id-check model  normalizer.safetensors  # looks at a trained model's saved statistics
```

Everything runs on local files and nothing is uploaded. The exit code is 1 when a range is found, so `check` can run as a
step before publishing.

**Clean before you train and before you publish.** A model trained on the original data still carries the numbers. Publish only one cleaned copy
of a dataset, because several copies could be averaged. Hidden folders such as `.git` and `.cache` are not copied, since
they can hold the original values.

## Why not just add noise or round the numbers?

We first thought ordinary Gaussian noise was enough. **That was wrong.** An arm often stands still, so the same reading repeats
for many frames, and averaging those frames removes the noise. Rounding fails for a different reason: the
rounded grid and the servo grid drift in and out of step, and that pattern gives the range away.

This tool gives each distinct joint value one secret random offset, then rounds to 0.1. The same value always moves by the
same amount, so averaging repeated frames gains nothing. The offsets are never saved.

Joints whose exact range came back under any of three attacks, on 24 public datasets (127 joints with a readable range):

| Cleaning method | Range recovered |
|---|---|
| None | 119 |
| Round to 0.1 | 12 |
| New Gaussian noise on every frame, sd 0.1 | 9 |
| Round to 0.2 | 1 |
| **This tool** | **0** |

`python research/compare_cleaners.py` runs the same attacks on made-up motion with no download, or on your own datasets.

## Does cleaning hurt training?

Not measurably in one test and very slightly in the other. Neither used a real arm.

| Test | Original | Cleaned |
|---|---|---|
| Predicting the next 16 actions, 16 real-arm datasets, 2 runs each | baseline | error +0.52% (95% interval 0.13% to 1.10%) |
| PushT simulation, 5 models each, 700 attempts each | 26.9% success | 26.5% success (difference -0.4 points, 95% interval -7.6 to +6.3) |

On average a value moves by 0.08, on a scale where the full joint range is 200 (100 for the gripper).
Details, including what we changed along the way, are in [research/RESULTS.md](research/RESULTS.md).

## What it does not do

- **It does not make a dataset anonymous.** Videos, backgrounds, task text, account names and timestamps are untouched, and any
  of them can identify you.
- **Resting pose and joint limits stay.** They are weaker clues, but clues: after cleaning, a simple comparison of joint
  extremes still linked 2.8% of same-account pairs in percent units, and 14.7% in degree units.
- **It cannot take back what is already public.** Older copies, and the version history of a repository, keep the original values.
- **`check` is not proof.** It looks for exact spacing. It does not run the stronger attacks, and it cannot decide for joints with
  fewer than 25 different values. Such joints are reported as UNSURE and are not cleaned.
- **Joints stored in degrees are skipped,** because they do not reveal the range. Recent LeRobot versions use degrees by default
  for most joints, but the gripper still uses percent.
- **`model` can miss leaks and can be wrong.** It sees only two values per joint and needs three matching joints before it reports anything.
- **Tested only on SO-100 and SO-101 style data in LeRobot format.** Not tested: a real arm running a policy trained on cleaned
  data, camera-based policies, and other robots.
- **This is not a problem of robot arms in general.** It comes from LeRobot's hand calibration combined with percent units. In a
  separate check of about 1,900 public LeRobot-format datasets from 11 other groups of arms, no group met our bar for a device ID. In several of them the
  step size is simply the encoder resolution, which every arm of that type shares. For three groups there was too little data to judge.
- **The ID belongs to a calibration, not to the metal.** Recalibrating an arm gives it a new one.

## Earlier work

Recovering the range from the step size is not our idea. It was posted before in a public Hugging Face discussion, as a way
to repair wrong units. We found no earlier work that uses it to link datasets or models, but our search was limited and we may
have missed some.

## Tests

```
pip install -e ".[test]"
pytest
```

MIT license.
