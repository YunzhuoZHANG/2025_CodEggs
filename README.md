# Polar cod egg thermal exposure

Reproduce the V5 exposure statistics, Table S1 and Figures 1, 2 and S1–S3 using the verified regional inputs. The upstream marine heatwave algorithm is credited to [Wenbo Jian's separate project](https://github.com/jianwenbo/2025_CodEggs_MHWs). This workflow starts from supplied detections and processed egg data. It does not identify new events, reconstruct original experimental normalization or infer model grid masks.

## Inputs

Use a read-only input tree. Put the three absolute directory names from `config/paths.example.yml` in a private `paths.yml` outside this checkout.

* Under `data_root`, supply `revisions/20261011/maintenance/data/event-id-int32-v1/codarea_mhw_{fixed,moving}baseline_compressed.nc`. Both digests in `config/science.yml` are mandatory. Older top-level files may contain overflowed event IDs and are never used.
* Also provide `heatwave_validation/check_all.mat` and `meanspace_wide.csv` in that subdirectory. Under `Polar cod TPC/` provide `egg data R.txt`, the trusted `tpc_gauss_logit.rds` and `tpc_{central_fit_95CI,Tstar_summary,temperature_ranges}.txt`.
* `map_dir` contains the Natural Earth 110m land shapefile and sidecars (4.1.0). No network access is needed.
* `reference` points to the equal-period archive described in [provenance](docs/provenance.md). Inputs and reference outputs are not distributed here. Request access from their respective providers.

## Run on a compute node

Use Python 3.11 with numpy 1.24.3, scipy 1.10.1, pandas 1.5.3, netCDF4 1.6.4, PyYAML 6.0.1, matplotlib 3.7.1, Pillow 10.4.0, Cartopy 0.24.1, Shapely 2.0.6 and pyproj 3.6.1. The reference used DejaVu Sans, R 3.6.3, GNU time and Poppler (pdftotext, pdftoppm). Preserve the reference environment for exact raster checks.

In a fresh job directory containing only the private paths file, set `repo` to the absolute checkout path and select a standard CPU allocation. Keep the checkout fixed until completion. The job directory and the checkout, input root, map directory and reference directory must be disjoint after symlink resolution. Neither may contain the other. Slurm opens logs before the script runs, so choose a verified independent job directory and set both log paths at submission.

```bash
sha=$(git -C "$repo" rev-parse HEAD)
sbatch --output="$PWD/%j.out" --error="$PWD/%j.err" \
  --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=6G --time=00:15:00 \
  "$repo/scripts/verify.sh" "$repo" "$sha"
```

The job runs `python -m unittest discover -s "$repo/tests"` with `$repo/src` on PYTHONPATH. It then runs `python "$repo/src/run.py" paths.yml --figures`. Inspect Slurm accounting, both output streams, `checksums.sha256` and `products/`. Expect annual_exposure.json, overall.csv, TableS1.csv, meanspace_wide.csv, posterior exports, figures and previews. An existing products directory causes a stop. Omit `--figures` for a numerical check alone, in a fresh allocation and directory.

The default replays stored posterior draws in base R. Only use a trusted serialized fit. A new optional fit needs brms, cmdstanr, dplyr, a working CmdStan toolchain and its own fresh compute directory. Run `Rscript --vanilla "$repo/R/tpc.R" fit "$data_root/Polar cod TPC"` there. It writes a new `tpc/` directory. Refitting is separate from the deterministic acceptance check.

## Historical notebooks

The ten root notebooks are retained unchanged. draw_box, draw_kde, draw_map and habitat2 explore earlier habitat results. draw_validate uses earlier validation material. read, readxls, train, predict and reshape belong to historical data preparation and prediction. None is the entry point for V5.
