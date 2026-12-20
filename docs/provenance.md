# Analysis provenance

The original project history starts here from [main at cd2dd6d](https://github.com/YunzhuoZHANG/2025_CodEggs/tree/cd2dd6dfed2c4775c0ae2dcdb76ffaca400febfa). The optional R fit derives from [the archived analysis branch](https://github.com/YunzhuoZHANG/2025_CodEggs/tree/be2e8049ee05c32c8827b9ebdc3fe1db779e14f1). The [independent MHW repository](https://github.com/jianwenbo/2025_CodEggs_MHWs/tree/1490ae546f05479152e9e3101fd00148142c798e) provides algorithm context. Its exact relationship to the supplied data production run remains unverified.

## Conventions

* Use the October 2026 event-ID repair. Each of eight regions has 104 years of 365 days. February has 28 days by analysis convention regardless of legacy calendar headers. Event ID zero means no event. Retain the stored labels and audit the four lower-inclusive boundaries in degrees Celsius.
* Annual days are counts with MHW flag 1, averaged equally over eight regions. Figure 1 uses the moving reference. Population SD describes interannual variability. The response curve and pointwise limits are posterior median and 2.5/97.5 percentiles. Warm crossings use 80% and 50% of the median curve maximum.
* Figure 2 and Table S1 count severe exposure in each region's specified months within each calendar year. Resample years within a period with replacement, 20,000 draws, using NumPy default_rng. Overall seeds add baseline, metric and period string lengths to 100. Regional seeds add region string length and zero-based period index to 1000. The four-year tail restarts at index zero and cannot win the peak ranking. Ties select the earliest interval. Month windows and geographic display boxes are distinct from numerical source masks.
* Conditional monthly SST pools finite MHW days by region. Missing months remain gaps. The composite averages available regional means equally. S1 shows both references. S2 reports moving-reference daily occurrence for optimum and severe categories. S3 aligns the supplied annual summaries for OISST (1982–2023), OSTIA (1982–2021) and the two model series (1982–2085). The observation products' upstream spatial weights are not reconstructed.

## Regression evidence required

The October equal-period analysis supplies `results/{overall-summary,table1-summary,tail4-summary}.json`, `results/{monthly-samples,all-category-statistics}.csv` and `results/figure_execution_equal20_v3/figure{3_frequency,4_sampling}_report.json`. Compare against the PNGs in `figures/` with suffix `_equal20.png` and stems Figure2_full_year_exposure, Figure3_regional_occurrence, Figure4_monthly_MHW_SST and Figure5_validation.

The November annual JSON is checked by its delivery SHA-256 including CRLF. Table cells, peak intervals, means, standard deviations, confidence limits and sample counts are tested separately. Supplementary and monthly panels retain the equal-period drawing logic. The two main pages are redrawn from source values and geographic geometries, with one shared category key and a 23-point seasonal legend strip. Their typography and coordinates can differ from prior assembled PDFs. Review the rendered previews in addition to numerical checks.
