# Vesicle detection and size analysis from paired T/F microscopy images

## Purpose

This workflow detects vesicles and measures their diameters from **transillumination (T)** images. Paired **fluorescence (F)** images provide supporting evidence for whether a T-derived candidate is retained. Fluorescence does not define the vesicle boundary because its signal is often broader and less sharply localized than the T rim.

The calibrated analysis retains a T-derived candidate when its fluorescence score is **at least 0.5**. All reported diameters remain based on the T circle fit.

## Method overview

1. Correct the slowly varying illumination background in the T image.
2. Propose approximately circular rims from multiple positive and negative intensity contours, closed Canny edges, and circular Hough voting.
3. Evaluate the radial intensity transition around each proposed circumference.
4. Refine the circle centre and radius using the circumferential rim response.
5. Remove duplicate rings, small fragments inside larger rims, and objects intersecting the field boundary.
6. Measure fluorescence support at each T-derived circle. The fluorescence score compares the median background-corrected signal inside the central 70% of the circle with a nearby annulus and divides the difference by a robust image-noise estimate.
7. Retain candidates with `F score >= 0.5` and calculate diameter as:

   `diameter (µm) = 2 × T-derived radius (pixels) × pixel size (µm/pixel)`

8. Inspect the full-resolution overlays before statistical analysis.
9. Display the selected size distributions with a violin plot and a beeswarm of all observations. The filled circle marks the median, the open diamond the mean, and the thick line the interquartile range.

## Software requirements

- Python 3.12
- NumPy
- SciPy
- scikit-image
- tifffile
- OpenCV (`opencv-python-headless` is sufficient)
- Pillow
- pandas
- Matplotlib
- seaborn
- Jupyter/nbformat/nbclient when regenerating the notebook

Example installation:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install numpy scipy scikit-image tifffile opencv-python-headless Pillow pandas matplotlib seaborn jupyter nbformat nbclient
```

## Expected data organization

Place each acquisition in its own folder. Each T field should have a corresponding F field with the same dimensions and spatial location. Keep the acquisition metadata so the pixel size can be read or verified.

Example:

```text
project/
├── 10min/           # T image
├── 10min f/         # paired F image
├── 1h t/
├── 1h f/
├── 2h t/
├── 2h f/
└── ...
```

The development images were 2400 × 2400 pixels with a pixel size of **0.158 µm/pixel**. Detection parameters were calibrated for these images. A different microscope, magnification, pixel size, contrast mode, or sample type requires validation and may require parameter adjustment.

## Running the current workflow

Run the following scripts from the project directory:

```bash
python detect_vesicles_t_only.py
python score_vesicle_fluorescence.py
python make_combined_review_page.py
python export_selected_blends.py
```

The main review page is then:

```text
vesicle_review_t_only/review.html
```

The selected population and fixed overlays at `F score >= 0.5` are in:

```text
vesicle_review_t_only/selected_f0p5/
```

The principal quantitative input is:

```text
vesicle_review_t_only/selected_f0p5/selected_candidates.csv
```

The improved analysis notebook and exported figure are in:

```text
notebook_review/vesicle_size_analysis_improved.ipynb
notebook_review/diameter_vs_time_improved.png
notebook_review/diameter_vs_time_improved.pdf
notebook_review/diameter_vs_time_summary.csv
```

## Output interpretation

- **Green circles** in the selected overlays are T-derived candidates whose fluorescence score is at least 0.5.
- Circle position and diameter come from T, even when the F signal extends beyond the boundary.
- Candidate counts depend on the detector and fluorescence threshold; they are not absolute proof of vesicle number.
- The fluorescence score is a screening metric, not a probability and not a quantitative comparison of fluorescence intensity between time points.
- Large fitted objects should be checked for touching vesicles or merged detections.
- Dirty or uneven backgrounds need extra review. The 4 h development field was particularly challenging.
- A field with no objects above the current threshold should not automatically be interpreted as containing no vesicles.

## Statistical considerations

Vesicles observed within one image field share preparation and imaging conditions. They should not be treated as independent biological replicates for hypothesis testing. Preserve the field identity in the data and use the image field or independent experiment as the replicate unit. Report both the number of fields and the number of selected vesicles.

The current plot is descriptive. It shows every selected object using a small-marker beeswarm over the violin density, together with the mean, median, interquartile range, and sample size.

## Validation before reuse

Before applying the method to a new dataset:

1. Manually annotate representative T/F image regions, including difficult backgrounds and small/large vesicles.
2. Compare automated and manual detections and report precision, recall, or agreement by size range.
3. Confirm that T and F images are spatially registered.
4. Verify the pixel size from acquisition metadata.
5. Review the selected overlays at full resolution.
6. Record any parameter changes and rerun the same settings for every comparable image.

## What to share

For reproducibility, share:

- this Markdown document;
- the analysis scripts listed above;
- the exact analysis notebook;
- dependency versions or a frozen environment file;
- the selected-candidate CSV and selection settings;
- the HTML review page and representative overlays;
- acquisition metadata, including pixel size, magnification, exposure, and preprocessing;
- a small example T/F pair when data policy permits;
- a stable link to the raw data if the TIFF files are too large to include directly.

Add the project authors, software license, version number, release date, and preferred citation before public distribution. Raw microscopy data are best placed in an institutional repository, Zenodo, OSF, or another durable archive, with the analysis files stored alongside them or in a version-controlled repository.

## Files used in the development analysis

- Interactive review: `vesicle_review_t_only/review.html`
- Selected overlay review: `vesicle_review_t_only/selected_f0p5/index.html`
- Selected measurements: `vesicle_review_t_only/selected_f0p5/selected_candidates.csv`
- Analysis notebook: `notebook_review/vesicle_size_analysis_improved.ipynb`
- Size summary: `notebook_review/diameter_vs_time_summary.csv`
- Scientific report: `vesicle_analysis_report.html`

