# Methods and Settings

## Data used

| Source | Used for |
|---|---|
| Capella X-band radar, 4 dates | Main competition images: brightness, texture and change |
| Sentinel-1 radar, late May to early November 2025 | Growth pattern through the cloudy monsoon |
| Sentinel-2 optical | Greenness and wetness on clear dates |
| ESA WorldCover 2021 | Finding cropland |
| Copernicus DEM (`refined/` only) | Height, slope and low-lying land |

All except Capella are downloaded from Microsoft Planetary Computer. Sentinel-2 had no usable July or August images under the cloud limit, so Sentinel-1 covers those months.

The model uses the map-aligned Capella preview images. In `combined/` and `refined/`, the original radar files are also converted to calibrated brightness, but only to print a check. Those values do not enter the model.

## Teacher: the first crop map

K-Means groups cropland pixels by their seasonal pattern. Each group is scored against simple crop rules:

| Crop | Main signs used in `refined/` |
|---|---|
| Rice | Low-lying, dark in early radar images, then strong growth |
| Cotton | Still green and dense in October |
| Maize | Strong in August, then drops by October |
| Groundnut | October drop, with less seasonal change |
| Bajra | Low greenness and little seasonal change |

Limits based on the assumed crop mix stop one crop from taking too many groups. In `refined/`, isolated pixels are then smoothed.

## Student: learning the map

- **Random forest:** learns the teacher map from Capella features. The `refined/` version also uses height data. Its predictions are used where Capella has coverage.
- **U-Net (`deep`):** learns from 22 layers of Capella, Sentinel and height data.
- **Ensemble (`ensemble`):** trains two U-Nets, skips uncertain teacher pixels, and averages predictions over rotated and flipped images.

The student is trained on the teacher's labels, not on field observations.

## Turning the map into hectares

In the notebooks in `refined/`:

1. A village total combines WorldCover cropland with the crop area found by the model.
2. The village crop mix is pulled towards the assumed regional mix.
3. Total and mix are multiplied to give hectares per crop.

`final_submission/` and `refined/step_student_areas.py` use iterative proportional fitting instead. It adjusts the table until village and crop totals agree.

`pipeline/` and `combined/` finish with 80% of the earlier results table and 20% of the scaled model result.

## Main settings

There is no `.env` file. Settings are near the top of the code. These are the defaults in the `refined/` notebooks:

| Setting | Default | Meaning |
|---|---|---|
| `DIST_SHARE` | Rice 0.12, Cotton 0.45, Maize 0.11, Bajra 0.07, Groundnut 0.25 | Assumed regional crop mix |
| `KHARIF_FRAC` | 0.85 | Share of mapped cropland assumed to grow these crops |
| `WC_BLEND` | 0.65 | Weight on WorldCover, rather than the model, for village totals |
| `MIX_SHRINK` | 0.80 | Pull towards the regional mix; 0 uses only the model, 1 only the regional mix |
| `TSCALE` | 0.90 | Final multiplier on all areas |
| `USE_CALIBRATION` | `False` | In `refined` and `pmfby`, also writes a blend with the earlier table |
| `W` | 0.30 | Model share in that optional blend |
| `W_SEAL` | 0.0 | In `sealed220`, model share in the final file; 0 means none |
| `EPOCHS` | 30 | Training rounds for the U-Nets |

Other folders use different values:

| Folder or file | Setting |
|---|---|
| `pipeline/` | `W_SAR = 0.20`, the model share in the final blend |
| `combined/` | `W = 0.20`, the model share in the final blend |
| `final_submission/` | `PRIOR_LAMBDA = 0.6`, the weight on district statistics |
| `refined/common_refined.py` | `PRIOR_LAMBDA = 0.5`, used by the separate scripts |
| `refined/step_student_areas.py` | `KHARIF_FRAC = 0.80` |

The mix in `final_submission/` uses 2008-09 district figures for rice, cotton and maize. Its bajra and groundnut values are estimates.

## Supplying your own village crop table

The `pmfby` notebook looks for a CSV among the Kaggle inputs or `external_crop_stats.csv` in its working folder. It accepts either layout below. The numbers are made up:

```text
VILLAGE,Rice_ha,Cotton_ha,Maize_ha,Bajra_ha,Groundnut_ha
Example Village,10,40,8,5,20
```

```text
Village,Crop,Area
Example Village,Rice,10
Example Village,Cotton,40
```

Only the crop mix is taken from this table. If no village matches, the notebook uses its normal estimate. District-level insurance data will not match.

## Output files

| File | Contents |
|---|---|
| `submission.csv` | Final hectares by village and crop |
| `submission_pure.csv` | Model-only result from `combined`, `sealed220` and `pipeline_pure` |
| `submission_final.csv` | Result from `pipeline` when run on a computer |
| `submission_calibrated.csv` | Optional blended result |
| `diagnostics.png` | Crop map and summary chart |
