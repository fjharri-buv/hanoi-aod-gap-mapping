# Hanoi AOD development data

Extract all files together. Run python -m pip install numpy and then python start_here.py. The example constructs one native-resolution masked case. Use only the masked input and visibility for prediction. Score only the withheld valid pixels. Keep the original reference separate.

Source: NASA MODIS Terra/Aqua MAIAC MCD19A2 Collection 6.1, h27v06, 550 nm AOD, nominal 1 km sinusoidal grid. December through February, winters 2023–24 and 2024–25. Source product DOI 10.5067/MODIS/MCD19A2.061.

- frames.csv links zero-based frame IDs to UTC overpass times, T (Terra) or A (Aqua), source layer and filename. Add seven hours for Hanoi local time. Multiple passes can occur on one date.
- hanoi.npz stores aod (scaled float32) and cloud (boolean) as [frame, row, column]. Tile rows 977:1177 and columns 953:1153. The square includes the surrounding region. Keep all layers, including empty ones, for provenance.
- outside.npz contains first-winter 64 x 64 patches wholly outside that square. patch holds AOD with at least 90% valid pixels. mask holds independent donor shapes with 20–65% cloud. The corresponding patch_index and mask_index rows give frame ID, tile row and tile column of the upper left pixel, all zero-based. Patch and mask numbers are independent.
- QA screen uses cloud class 1, AOD quality 0 and raw values -100 through 8000 scaled by 0.001. NaN denotes unavailable AOD. Only cloud class 3 is marked True in cloud and donor masks. Other missing pixels are not necessarily clouds.

Use first-winter data for development. Keep the second winter untouched for evaluation. Final splits, donor assignments and high-AOD threshold are pending. Group by date and separate donor dates between splits. Fit the 90th percentile on training retrievals only. No coarse resampling is required.

These are derived arrays. The original HDF reader and pilot scripts require full tiles. Raw QA bitfields and surface PM2.5 station observations are excluded.
