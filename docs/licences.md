# Data licences, and what licence the model can have

I am not a lawyer. This is how I reasoned, written down so it can be checked.

## What each dataset says

| Dataset                                            | Licence of the dataset                                                    | Licence of each clip                                                                                               | How I use it                                                         |
| -------------------------------------------------- | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------- |
| [FSD50K](https://zenodo.org/records/4060432)       | CC BY 4.0                                                                 | Stated per clip in its metadata. Dev set: 14,959 CC0, 20,017 CC BY 3.0, 4,616 CC BY-NC 3.0, 1,374 CC Sampling+ 1.0 | Fit on the CC0 and CC BY clips of the dev set. Test on the eval set. |
| [ESC-50](https://github.com/karolpiczak/ESC-50)    | CC BY-NC 3.0                                                              | Listed per clip in its LICENSE file: 868 CC0, 900 CC BY, 170 CC BY-NC, 60 Sampling+, 2 not listed                  | Test only                                                            |
| [UrbanSound8K](https://zenodo.org/records/1203745) | CC BY-NC (3.0 in the README inside the archive, 4.0 on the Zenodo record) | Not shipped per clip                                                                                               | Test only                                                            |

All three are cut from recordings on [Freesound](https://freesound.org), where each uploader picks a licence.

I read the licence text in each archive, not a summary. The checksums of the archives I read are in [`data/sources.json`](../data/sources.json).

## The question

Several thousand clips are "non-commercial". Can a model trained on them be published under a licence that allows commercial use?

I do not think anyone can answer that with certainty today, and I decided I did not need to.

**What is unsettled.** A licence like CC BY-NC bites when you do something copyright reserves to the owner. Whether training a model is such a thing depends on the country. Creative Commons' own FAQ says its licences apply "in any situation that requires permission under copyright", that text and data mining in the United States is generally fair use and so outside the licence, and that where permission is needed the conditions must be respected ([FAQ, "Artificial intelligence and CC licenses"](https://creativecommons.org/faq/#artificial-intelligence-and-cc-licenses), read 2026-12-24). Canada, where I am, has no explicit text-and-data-mining exception that I know of. Whether model weights are an "adaptation" of the clips they were trained on is a separate open question.

**What is not unsettled.** A person who chose "non-commercial" for their recording said what they wanted. If I train on it and publish weights that anyone may sell, I have routed around that choice whether or not a court would stop me. A permissive licence is also a statement to the people downstream that they may use the thing commercially. I cannot honestly make that statement about weights whose training data said otherwise.

So the model is trained only on clips whose licence lets anyone do anything, given credit.

## What that means in practice

- **Fit set.** FSD50K dev clips licensed CC0 1.0 or CC BY 3.0. "Fit" means every use that can change the shipped model: training, any choice between models, temperature, threshold, quantisation calibration. `tests/test_splits.py` fails if any other licence appears in the fit set.
- **CC Sampling+ is excluded too.** It is a retired licence with its own conditions (no advertising use). Not worth arguing about for 1,374 clips.
- **Attribution.** CC BY asks for credit. [`data/manifests/ATTRIBUTION.csv`](../data/manifests/ATTRIBUTION.csv) lists every fit clip with its Freesound id, uploader, licence and link. CC0 clips need no credit and are listed anyway. A test checks the list is exactly the fit set.
- **ESC-50 and UrbanSound8K are used only to measure.** No parameter, threshold or design decision was chosen on them. Running a finished model over a clip and counting the errors is, I think, about as non-commercial as a use gets, and none of their audio is redistributed. Their per-clip licences would let me train on some of their clips, but the selection and labels are the NC-licensed part, so I did not.
- **The cost is measured, not guessed.** See "What the clean set costs" in the README. That comparison model was trained on all licences for the measurement and its weights were not kept.
- **The reference model.** The Audio Spectrogram Transformer I compare against was trained on AudioSet, which is YouTube audio under whatever terms its uploaders had. I use it as a yardstick. I did not distil from it or initialise from it, for the same reason I did not train on the NC clips: the small model's provenance should be simple.

## The conclusion

| Thing                            | Licence       | Why                                             |
| -------------------------------- | ------------- | ----------------------------------------------- |
| Code                             | MIT           | Mine                                            |
| Model weights and their metadata | **CC BY 4.0** | See below                                       |
| `ATTRIBUTION.csv`, `fsd50k.csv`  | CC BY 4.0     | Derived from FSD50K's metadata                  |
| `esc50.csv`, `urbansound8k.csv`  | CC BY-NC      | Derived from those datasets' metadata           |
| `web/clips/*.wav`                | CC0           | Seven Freesound clips whose uploaders chose CC0 |

Why CC BY 4.0 for the weights and not MIT:

1. If weights are an adaptation of the training clips, CC BY 3.0 lets me license the adaptation under other terms provided the credit travels with it. CC BY 4.0 with the attribution file does that. MIT's notice is about software and says nothing of the uploaders.
2. If weights are not an adaptation, they are mine to license, and CC BY 4.0 is still the right shape for a data-like artefact.
3. Either way the person downstream gets one plain rule: use it for anything, keep the credit.

CC BY 4.0 permits commercial use. Nothing in the fit set forbids it.

## What I would change if I were wrong

If training turns out to need no permission at all, I gave up about 4,600 clips for nothing, and the README says what that cost. If it turns out to need more than CC BY gives, the attribution file already identifies every clip, so anyone can retrain on a narrower set with `--licences` in `train/train.py` and the manifest.
