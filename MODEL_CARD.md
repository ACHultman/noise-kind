# Model card: noise-kind 0.1.0

## What it is

A classifier for short recordings of everyday noise. Input: about two seconds of mono audio. Output: a calibrated probability for each of eight categories, and one answer, which can be "not sure".

|              |                                                                                                                                               |
| ------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Categories   | construction, music, traffic, dog, voices, alarm, aircraft, other                                                                             |
| Architecture | Depthwise-separable CNN, 184,072 parameters, on 64-band log-mel windows of 1.96 s                                                             |
| Files        | `noise-kind.int8.onnx` (245,952 bytes, the one to use), `noise-kind.fp32.onnx` (736,021 bytes)                                                |
| Front end    | Version 1, specified in [spec/frontend.md](spec/frontend.md). The model is only valid with it.                                                |
| Speed        | About 6 ms per classification in Chromium and WebKit, 9 ms in Firefox, on a fast laptop. 1.5 ms of that is the model. Not measured on phones. |
| Trained      | From scratch, 60 epochs, about 8 minutes on an Apple M5 Pro. No pretrained weights, no distillation.                                          |
| Licence      | Weights CC BY 4.0. Code MIT. See [MODEL_LICENSE.md](MODEL_LICENSE.md).                                                                        |
| Made by      | Adam Hultman, December 2026                                                                                                                   |

## What it is for

Suggesting a category in a noise diary, on the person's own phone, where they can see the suggestion and overrule it. That is the whole intended use.

## What it is not for

- **Evidence.** The output is a guess about a kind of sound. It is not a finding that construction, a party or a dog was present, and it says nothing at all about who or what was responsible. Do not put it in a complaint, a report to a landlord or a tribunal as if it were an observation. The person who heard the sound is the witness.
- **Monitoring people.** It is not built or tested for surveillance, for detecting speech or its content, or for identifying anyone. "Voices" means "sounds like human voices", from a baby crying to applause.
- **Safety.** It will miss alarms. Do not use it to tell someone whether a smoke alarm is sounding.
- **Unattended decisions.** Every use should leave a person able to see and correct the answer.

## Training data

FSD50K's development set, restricted to clips whose Freesound uploader chose CC0 1.0 or CC BY 3.0: 31,962 clips for fitting (28,994 train, 2,968 validation). Each is listed with its uploader and licence in [data/manifests/ATTRIBUTION.csv](data/manifests/ATTRIBUTION.csv). Clips under non-commercial licences were not used, and neither were 721 clips that are the source recordings of ESC-50 or UrbanSound8K test clips, nor 9 near-duplicates of test clips. [docs/licences.md](docs/licences.md) gives the reasoning.

The eight categories are a mapping from FSD50K's 200 labels, in [data/taxonomy.json](data/taxonomy.json). A clip counts for a category only if raters marked that sound as the main one in the clip.

|                | construction |  music | traffic | dog | voices | alarm | aircraft |  other |
| -------------- | -----------: | -----: | ------: | --: | -----: | ----: | -------: | -----: |
| Training clips |          499 | 10,479 |     837 | 223 |  2,374 |   366 |       88 | 14,128 |

The imbalance is in the results. Read the per-class table, not the average.

These are recordings people chose to upload to a sound library: clean, close to the source, one sound at a time, mostly made with decent microphones. They are not recordings of a neighbour's renovation heard through a bedroom wall.

## Results

Full tables, with intervals: [eval/results/RESULTS.md](eval/results/RESULTS.md). Shipped 8-bit model:

| Test set                                          | Clips | Accuracy | Macro-F1 (95 % interval) |
| ------------------------------------------------- | ----: | -------: | -----------------------: |
| FSD50K eval (same kind of data, unseen uploaders) | 8,167 |   83.7 % |    62.5 % (59.7 to 64.8) |
| ESC-50 (never seen)                               | 1,960 |   80.1 % |    62.8 % (57.8 to 67.9) |
| UrbanSound8K (never seen, street recordings)      | 8,732 |   46.0 % |    50.0 % (46.8 to 53.3) |

Always answering "other" scores 65.3 % accuracy on FSD50K eval. Accuracy is a poor summary here; macro-F1 treats the categories equally.

Per category on FSD50K eval:

|              | Clips | Precision | Recall | F1 (95 % interval) |
| ------------ | ----: | --------: | -----: | -----------------: |
| construction |   183 |      31 % |   21 % |    25 % (19 to 32) |
| music        | 1,517 |      83 % |   80 % |    82 % (80 to 83) |
| traffic      |   303 |      49 % |   60 % |    54 % (49 to 58) |
| dog          |    56 |      71 % |   70 % |    70 % (60 to 80) |
| voices       |   572 |      75 % |   83 % |    79 % (76 to 81) |
| alarm        |   147 |      51 % |   53 % |    52 % (45 to 59) |
| aircraft     |    57 |      63 % |   39 % |    48 % (34 to 60) |
| other        | 5,332 |      90 % |   90 % |    90 % (89 to 90) |

A pretrained transformer 470 times the size, with a linear probe on the same training clips, scores 69.9 % macro-F1 on FSD50K eval, 78.8 % on ESC-50 and 60.5 % on UrbanSound8K. So there is headroom, most of it on data unlike the training data.

## Confidence and "not sure"

The probabilities are temperature-scaled (T = 0.674) on 1,302 validation clips from uploaders with nothing in the training split. On FSD50K eval the expected calibration error is 3.6 %.

The model answers "not sure" when its top probability is under 0.475. That threshold was the lowest that made answers right 90 % of the time on the calibration clips. It did not carry over:

| Test set          | Answers given | Right when it answers |
| ----------------- | ------------: | --------------------: |
| Calibration clips |          96 % |                  90 % |
| FSD50K eval       |          96 % |                  85 % |
| ESC-50            |          94 % |                  82 % |
| UrbanSound8K      |          91 % |                  48 % |

Two things to take from that. The threshold was chosen on 1,302 clips and that is too few to pin it down: other training seeds pick 0.49 to 0.57. And calibration is a property of a model on a distribution. On UrbanSound8K the calibration error is 28 %. On a phone it is unknown.

## Robustness

Simulated, on FSD50K eval. [RESULTS.md](eval/results/RESULTS.md#robustness) has 35 conditions. In short, macro-F1 from 62.5 %:

- **Costs a point or less:** fixed gain (the front end divides it out), sample rates from 16 to 48 kHz, a 100 or 200 Hz high-pass, clipping 6 dB over.
- **Loses 1 to 5 points:** automatic gain control, a gain that jumps mid-clip, a 200 Hz to 6 kHz phone band, a 300 Hz to 3.4 kHz telephone band, a 400 Hz high-pass, low-pass at 500 Hz to 2 kHz, clipping 12 dB over, pink noise at 20 dB SNR.
- **Loses 7 to 16 points:** 8 kHz audio, clipping 20 dB over, pink noise at 10 or 5 dB SNR, low-pass at 250 or 125 Hz.
- **Stops working:** pink noise at 0 dB SNR (38.2 %), and the through-a-wall simulations with a noise floor (49.4 % down to 23.8 %).

The wall result deserves its own sentence. A low-pass filter alone costs little, because the front end normalises level and the model can still see the shape of what is left. A real wall also makes the sound quiet, so the room's own noise is no longer negligible. With a 250 Hz low-pass at 24 dB per octave and a noise floor 10 dB under the signal, recall is 0 % for construction and aircraft, 2 % for dog, 5 % for alarm, 15 % for voices, 45 % for music. The model answers "other" 85 % of the time and is still confident: it gives an answer for 97 % of clips.

So the confidence does not fall when the input gets worse. Under noise the model becomes confidently wrong, not unsure. Do not read a high confidence as a sign the recording was good enough.

## Known failures

[docs/error-analysis.md](docs/error-analysis.md) has examples. The main ones:

1. Construction is mostly missed. Hammering is indistinguishable from other thumps in two seconds.
2. Steady machinery the model has no category for (air conditioners, fans, washing machines) is often called traffic.
3. Bells, ringtones and car horns are confused with music.
4. Singing and rap are called voices.
5. Aircraft was trained on 88 clips and should not be trusted.
6. Background sounds do much worse than foreground ones: 33 % against 53 % accuracy on UrbanSound8K's own split.

## What has not been measured

Everything that matters most for the intended use.

- **Real phones.** No recording in any test set here is known to have been made with a phone's microphone through a browser. The robustness tests are filters and noise applied to clean recordings. They are my guesses at what a phone does.
- **Real rooms.** No reverberation was simulated. No recording has a wall in it.
- **Real prevalence.** In a bedroom at night the right answer is nearly always "nothing" or "other". The false-alarm rate per hour of ordinary room sound is not measured. With traffic precision at 49 % on clean data, I expect it to be poor.
- **Mixtures.** Test clips are mostly one sound. Music and voices together, a dog over traffic: not measured.
- **The microphone path in Safari.** The demo's microphone code is tested in Chromium and Firefox with a fake device. Playwright's WebKit has no fake microphone, so that path is untested there, and it has never been run on an iPhone.
- **Phones' speed and memory.** Latency and memory were measured in three desktop browser engines on a fast laptop.
- **People.** Whether a suggested category helps or misleads someone keeping a noise diary has not been studied.

I expect real performance to be worse than every number on this page. I do not know by how much.

## What validating it on phones would take

1. **Recordings through the real path.** The app's own `getUserMedia` call, on the phones people have: at least ten models across iOS Safari and Android Chrome, old and new. Record what `MediaStreamTrack.getSettings()` reports for gain control and noise suppression, because browsers do not always honour the request to turn them off.
2. **Labels from the person who was there, at the time.** Category, where the source was (same room, next room, outside), windows open or shut. Labels added later from memory are worth much less.
3. **Enough events.** To know a category's recall to within ten points either way needs about 100 events of it. They must come from many homes: 100 events from three flats tell you about three flats. I would want 30 homes or more and analyse by home, not by clip.
4. **The quiet hours.** Several nights of ordinary room sound per home with nothing notable happening, to count false alarms per hour. This is the number that decides whether the feature is tolerable.
5. **No audio needs to leave the phone for the measurement.** Accuracy, calibration and false-alarm rate need only the model's output, the person's label and the device. The study can log those and discard the sound. Audio is needed only to retrain, which is a separate consent.
6. **A reference microphone beside the phone, in a few homes,** to separate what the phone does from what the room does.
7. **Then recalibrate.** Fit the temperature and threshold on that data, per platform if they differ, and report again.

Until that exists the honest description of this model is: works on sound-library recordings, promising on tidy recordings from elsewhere, untested where it is meant to be used.

## Changes

See [CHANGELOG.md](CHANGELOG.md). A model is tied to a front-end version. Version 1 here.
