# pavement-crack-traditional

## LAB + Gabor preprocessing

The preprocessing step extracts the L* luminance channel from each image in
`data/raw/images/Img`, then applies a Gabor filter bank at multiple
orientations and frequencies. It writes the luminance channel and combined
Gabor response maps to `data/outputs/lab_gabor`.

Run the batch from the repository root:

```bash
python src/preprocessing/lab_gabor.py
```

The single-image function `run_lab_gabor_single` can also be imported and
called with custom Gabor frequencies, orientations, and output paths.
