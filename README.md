# Village Crop Area Mapping from Radar Satellite Images

This project estimates how many hectares of **rice, cotton, maize, bajra and groundnut** were grown in each of 29 villages near Vadodara, Gujarat, during the 2025 Kharif (monsoon) season.

It was built for the ANRF AISEHack 2.0 Round 1 SAR Crop Mapping Challenge on Kaggle. The organisers supplied four Capella radar images and the village boundaries, but no examples showing which crop grew where. The code therefore has to infer crops from how fields change through the season.

## How it works

1. **Line up the images.** Radar, optical, height and land-cover data are placed on one 10-metre grid.
2. **Make a first crop map (the "teacher").** Similar cropland pixels are grouped, then each group is given a crop using farming rules. For example, rice fields are flooded early in the season, while cotton is still standing in October.
3. **Learn from that map (the "student").** A random forest or a U-Net neural network learns the teacher's map.
4. **Add up each village.** Pixels become hectares, which are adjusted using cropland totals and an assumed regional crop mix.
5. **Write the result** as one row per village and one column per crop.

[METHODS.md](METHODS.md) has the details and settings.

## Which version should I use?

Start with `refined/sar_crop_mapping_refined.ipynb`. The folders show how the project developed:

| Folder | What it contains |
|---|---|
| `pipeline/` | First version. Blends the radar estimate with an earlier results table. |
| `pipeline_pure/` | Experiment without that table in the estimate. |
| `final_submission/` | Uses district crop statistics instead of the table. |
| `combined/` | Adds more radar features. Writes a model-only result, then a blended one. |
| `refined/` | Latest work, with height data and monthly optical images. |

The notebooks in `refined/` are:

| Notebook | What it does |
|---|---|
| `sar_crop_mapping_refined.ipynb` | Main version, using a random forest |
| `sar_crop_mapping_deep.ipynb` | Uses one U-Net; needs a GPU |
| `sar_crop_mapping_ensemble.ipynb` | Averages two U-Nets; needs a GPU |
| `sar_crop_mapping_pmfby.ipynb` | Can use a village crop table that you supply |
| `sar_crop_mapping_sealed220.ipynb` | Runs the model, but outputs the earlier results table by default |

## Results

Scores are mean squared error on the competition leaderboard, so lower is better. They were noted during the competition and are not recalculated by this code.

| Result | Score |
|---|---|
| Refined random forest | 933 |
| Single U-Net | 861.333 |
| Earlier results table | 220.847 |

**The 220.847 score is not a result of the models here.** It belongs to an earlier table whose creation cannot be reproduced from this code. With its default setting, the `sealed220` notebook runs the full model and then writes that table as `submission.csv`. The model's own estimate goes to `submission_pure.csv`.

## Good to know

- There was no ground truth, so "student accuracy" only means agreement with the teacher map, not real-world accuracy.
- The regional crop mix in `combined/` and `refined/` was partly guided by leaderboard feedback, and later settings were tuned against the earlier table. These are not fully independent estimates.
- The Capella images cover only part of the area. Sentinel data fills the rest.
- The summary text at the end of some notebooks describes earlier steps. Where it differs from the code, [METHODS.md](METHODS.md) follows the code.
- The competition data, generated files and earlier results table are not included.

## Getting started

Follow [SETUP.md](SETUP.md). Kaggle is the easiest way to run it.
