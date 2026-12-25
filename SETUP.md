# Setup

## Option 1: Kaggle (easiest)

1. Sign in to Kaggle with an account that has access to the competition data.
2. Create a notebook and import `refined/sar_crop_mapping_refined.ipynb`.
3. Add the ANRF AISEHack 2026 Round 1 competition data as an input.
4. In the notebook settings, turn **Internet on**. The satellite downloads need it, but no account or key.
5. For the `deep` or `ensemble` notebook, also choose a **GPU**.
6. Choose **Run All**.
7. Download `submission.csv` from the output section.

The notebooks in `pipeline/` and `final_submission/` only find the data when it sits directly under `/kaggle/input/<name>/`. The `combined/` and `refined/` notebooks search all subfolders.

## Option 2: Windows computer

1. Install Python 3.12.
2. Install the packages:

   ```powershell
   pip install numpy pandas scipy scikit-learn rasterio geopandas pystac-client planetary-computer odc-stac matplotlib nbconvert ipykernel
   ```

3. The code uses the fixed folder `D:\linux_workspace\crop mapping`. Put the project there, or change that path wherever it appears.
4. Put the competition folder inside it, keeping its original name: `anrf-aise-hack-2026-round-1-sar-crop-mapping-challenge`.
5. Run the main notebook:

   ```powershell
   cd "D:\linux_workspace\crop mapping\refined"
   python -m nbconvert --to notebook --execute --inplace sar_crop_mapping_refined.ipynb
   ```

The first run downloads satellite data and saves it in a `cache` folder. Later runs reuse it. Allow several gigabytes of free space.

## Expected competition files

```text
anrf-aise-hack-2026-round-1-sar-crop-mapping-challenge/
  CAPELLA_C14_SM_SLC_HH_<date>.../    four folders, one per image date
    CAPELLA_C14_SM_SLC_HH_....tif
    CAPELLA_C14_SM_SLC_HH_....json
    CAPELLA_C14_SM_SLC_HH_..._extended.json
    CAPELLA_C14_SM_GEO_HH_..._preview.tif
  villages_clean/
    villages_clean.shp                with its .dbf, .prj, .shx and .cpg files
```

The village file must have `ID` and `VILLAGE` columns.

## The missing results table

The earlier results table has been removed from the notebooks. Only its heading remains, beside `PHASE1_CSV`.

| What you want to run | Is the table needed? |
|---|---|
| `refined`, `deep`, `ensemble` and `pmfby` notebooks | No, with default settings |
| `final_submission` notebook | No |
| `sealed220`, `combined` and `pipeline` notebooks | Yes. Without it, the final result is empty or unusable. |
| `build_notebook.py`, `build_combined.py`, `build_refined.py` | Yes, as `submission.csv` in the main project folder |
| `pipeline/step3_teacher.py`, `pipeline/step5_areas.py` | Yes, same file |
| `step5_areas_pure.py`, `step_student_areas.py` | Only for a comparison after the result is saved. They stop with an error there if it is missing. |

To restore it in a notebook, paste the rows under the heading. The layout is below, with made-up numbers:

```text
ID,Rice_ha,Cotton_ha,Maize_ha,Bajra_ha,Groundnut_ha
1,10.0,40.0,8.0,5.0,20.0
2,12.0,35.0,6.0,4.0,18.0
```

## Running the separate scripts

- **`pipeline/`**: run `step1_capella.py` to `step5_areas.py` in number order.
- **`pipeline_pure/` and `final_submission/`**: first run steps 1 and 2 in `pipeline/`, because these folders reuse its downloads. Then run steps 3, 4 and 5.
- **`refined/`**: run the refined notebook first to create the shared downloads, then `step_teacher.py` and `step_student_areas.py`. `fetch_extra.py` downloads only the height and monthly optical data.

The `build_*.py` scripts recreate notebooks and overwrite the existing copy. In `refined/`, `make_deep.py`, `make_pmfby.py` and `make_sealed.py` start from the refined notebook. `make_final.py` starts from the deep notebook and creates the ensemble one.

`refined/disaggregate.py` cannot run from a fresh download. It needs `refined/cache/raw_areas.npy`, which no script here creates.
