# Error analysis

What the shipped model gets wrong, with examples. Every number here comes from `eval/results/error_analysis.json` and `eval/results/int8.json`, which `eval/error_analysis.py` and `eval/evaluate.py` write. The clip numbers are Freesound ids: `https://freesound.org/s/<id>/` plays the clip.

The short version: it knows music, speech and barking. It mostly does not know construction. It calls unfamiliar machinery "traffic". Its confidence means something on data like its training data and much less on anything else.

## The size of the problem

On FSD50K's eval set the model is wrong on 1,331 of 8,167 clips. The "not sure" threshold catches 160 of them. The other 1,171 are wrong answers given with confidence above the threshold. So the threshold removes 12 % of the errors. It is a filter for the worst cases, not a guarantee.

When the model says "not sure", its best guess would have been right 48 % of the time. That is about what "not sure" should mean.

## 1. Construction is mostly missed

Recall 21 %. Of 183 construction clips, 125 are called "other".

| FSD50K label  | Clips | Called construction | Mostly called |
| ------------- | ----: | ------------------: | ------------- |
| Hammer        |    55 |                   8 | other (43)    |
| Sawing        |    48 |                  19 | other (27)    |
| Drill         |    27 |                   8 | other (16)    |
| Tools         |    20 |                   0 | other (16)    |
| Filing (rasp) |    16 |                   1 | other (13)    |
| Chainsaw      |    10 |                   3 | other (5)     |

Two causes, and I think the first matters more.

**The category is not one sound.** A hammer is a series of thumps. A thump is also a door, a footstep, a dropped box, and all of those are "other". With two seconds and no context, "hammer" and "knock" are the same signal. The clip `17012`, "hammering 2.wav", is called other at 99.6 %. `244985`, "Repair_metal.wav", is a hammer on metal and is called music at 99.9 %, because a struck metal bar is, acoustically, a percussion instrument. A person tells these apart by knowing where they are.

**There is not much of it.** 499 training clips, against 10,479 of music. The clips are also close-miked single tools, not a building site.

The other test sets agree. UrbanSound8K's jackhammer is recognised 20 % of the time and its drilling 32 %. ESC-50's chainsaw 25 %, hand saw 40 %.

This is the category a noise app most wants. It is the one the model is worst at. If you take one thing from this page, take that.

## 2. Unfamiliar steady machinery is called traffic

| Sound, test set               | Clips | Called traffic |
| ----------------------------- | ----: | -------------: |
| Air conditioner, UrbanSound8K | 1,000 |            330 |
| Jackhammer, UrbanSound8K      | 1,000 |            334 |
| Washing machine, ESC-50       |    40 |             18 |
| Helicopter, ESC-50            |    40 |             24 |
| Airplane, ESC-50              |    40 |             18 |
| Chainsaw, ESC-50              |    40 |             14 |
| Vacuum cleaner, ESC-50        |    40 |             11 |
| Microwave oven, FSD50K        |    59 |             18 |
| Mechanical fan, FSD50K        |    50 |             15 |

"Traffic" has become the model's word for broadband low-frequency rumble. In a flat, that describes the fridge, the extractor fan, the boiler and the neighbour's air conditioner. I expect "traffic" to be over-reported indoors. The simulated wall does not make this worse in the way I guessed it would: with a low-pass alone the share of answers that are "traffic" rises only from 4.6 % to 7.7 %, and once a noise floor is added everything drifts to "other" instead.

Aircraft has the same problem from the other side: 39 % recall on FSD50K, and on ESC-50 most helicopters are called traffic. With 88 training clips I would not trust this class at all.

## 3. Things that ring are called music or alarm

Church bells are labelled "other" in my taxonomy. The model calls 26 of 37 "music" on FSD50K and 33 of 40 on ESC-50. It also sends pot lids (`90656`, "Deep Wok Lid Gong.wav"), a pencil tapped on a table (`316956`), and four hits on a PVC pipe (`321802`, `321805`, `321808`, `321809`) to music, all above 99 %.

In the other direction, phone ringtones are labelled "alarm" and 15 of 32 are called music. `324423` is a ringtone played on a piano. Marimbas are called alarm 8 times in 21, because a marimba is what a phone alarm is made of.

Some of these are the model being wrong. Some are the taxonomy being arbitrary: is a church bell music? Is a ringtone? I fixed the mapping before training and did not move it afterwards to make the numbers better. Car horns, for the same tonal reason, go to music 11 times in 27 on FSD50K and 133 times in 429 on UrbanSound8K.

## 4. Singing is called voices

Male singing: 22 of 34 called voices. Rapping: 11 of 11. Female singing: 17 of 40. FSD50K files these under music, so each is an error. For a noise log it hardly matters which one a neighbour's party gets, but it means the two categories should be read together.

Eight of the forty most confident errors are one uploader's singing and rapping (`361028`, `361029`, `380634`, `380636`, `418782`, `418784`, `418785`, `432211`). Errors cluster by recording, which is why the confidence intervals from clip-level bootstrap are a little too narrow.

## 5. Short human noises

Coughs (8 of 67), sneezes (23 of 55) and gasps (7 of 39) are called voices. They are labelled "other" because they are not speech. A cockerel (`21711`, "galo.wav") is called voices at 99.9 %, and on ESC-50 17 of 40 hens are. Cats are called voices 12 times in 68.

## 6. Weak labels I could not fix

FSD50K labels a clip, not a moment. A clip labelled "Dog" without "Bark" is often a dog panting or whining: 2 of 13 are recognised, against 36 of 42 for "Bark". "Children playing" (2 of 14) is mostly a playground heard from a distance. The model has learned the foreground version of each class.

## How it changes away from home

**UrbanSound8K is the closest thing here to a street.** Accuracy falls from 84 % to 46 %. Two things in that number:

- Its clips are marked foreground or background by the annotators. Foreground: 53 % accuracy. Background: 33 %. A phone in a bedroom hears everything as background.
- The model retreats to "other": 44 % of its answers on a set where "other" is 16 % of the clips. When it does name one of the seven it is usually right about construction (91 % precision), dog (99 %) and alarm (92 %). So on this set its named answers are fairly trustworthy and its "other" is not.

**Calibration does not survive the move.** Expected calibration error is 3.6 % on FSD50K eval, 3.4 % on ESC-50, and 28 % on UrbanSound8K. The threshold that gives 85 % accuracy on answered clips at home gives 48 % there, and still answers 91 % of clips. The confidence number is only honest on data that resembles the training data. That is the usual finding for temperature scaling and it applies here in full.

**ESC-50 flatters the model a little.** Half of ESC-50's clips come from Freesound uploaders who also have clips in my training set (different recordings, same people, often the same microphone and room). Macro-F1 on that half is 69 %. On the half from uploaders the model has never heard it is 58 %. The second number is the fairer one. I report the whole set as the headline because the folds are the dataset's own, and say so here.

## What I would do about each

| Problem                   | What would help                                                                   | Why I did not                                           |
| ------------------------- | --------------------------------------------------------------------------------- | ------------------------------------------------------- |
| Construction              | Field recordings of real building work at a distance, and a longer context window | There are none in the licence-clean data I used         |
| Traffic as catch-all      | A "machinery" class with fans, compressors and appliances                         | It is a change of taxonomy, so a new model, not a patch |
| Aircraft                  | More data, or drop the class                                                      | 88 clips is what CC0 and CC BY gave me                  |
| Calibration under shift   | Calibrate on recordings from the target device                                    | There are none yet                                      |
| Bells, ringtones, singing | Nothing; the boundary is arbitrary                                                |                                                         |
