# AI-generated image detector

Can a model tell real photos from AI-generated ones, and does it still work on generators it has never seen? Two detectors are compared: a classical one built on OpenCV forensic features (FFT spectrum, noise residual, error level analysis) with a random forest, and a fine-tuned ResNet18. Both train on real images and one generator (Stable Diffusion 1.4), then are tested on three unseen generators and on degraded images.

## Results

## Results

Evaluated two approaches — a baseline model and a CNN classifier — using ROC AUC to measure real-vs-AI-generated image discrimination. Testing covered Stable Diffusion 1.4 (seen generator) and SDXL, Midjourney, and DALL-E 2 (unseen generators).

### Baseline Model

| Generator | Clean | JPEG Q50 | Half Resolution | Blur |
|---|---:|---:|---:|---:|
| SD 1.4 (Seen) | 0.800 | 0.678 | 0.609 | 0.612 |
| SDXL (Unseen) | 0.649 | 0.659 | 0.354 | 0.382 |
| Midjourney (Unseen) | 0.589 | 0.601 | 0.465 | 0.483 |
| DALL-E 2 (Unseen) | 0.504 | 0.291 | 0.525 | 0.546 |

### CNN Classifier

| Generator | Clean | JPEG Q50 | Half Resolution | Blur |
|---|---:|---:|---:|---:|
| SD 1.4 (Seen) | 0.996 | 0.996 | 0.995 | 0.994 |
| SDXL (Unseen) | 0.551 | 0.561 | 0.588 | 0.585 |
| Midjourney (Unseen) | 0.875 | 0.849 | 0.815 | 0.813 |
| DALL-E 2 (Unseen) | 0.477 | 0.460 | 0.472 | 0.468 |

### Key Observations

- The CNN achieved excellent discrimination on the seen Stable Diffusion 1.4 generator, maintaining ROC AUC above 0.99 across all tested conditions.
- Generalization varied across unseen generators, with Midjourney achieving the strongest CNN results.
- SDXL and DALL-E 2 exposed limitations in cross-generator generalization.
- Image transformations such as JPEG compression, downscaling, and blur were used to evaluate robustness.

**Note:** ROC AUC measures discrimination between real and generated images. Results on unseen generators highlight the importance of evaluating generalization beyond the training distribution.

## Run it

```
pip install -r requirements-dev.txt
python prepare_data.py 1000     # streams a subset of the dataset into data/
python baseline.py              # trains the random forest and prints results
python cnn.py                   # fine-tunes ResNet18 (a GPU helps) and prints results
uvicorn app.main:app --reload   # http://127.0.0.1:8000
python -m pytest
```

Docker: `docker build -t ai-image-detector . && docker run -p 8000:8000 ai-image-detector`

## Method notes

- All images are center-cropped, resized to 256px, and saved as JPEG q95, so the models cannot cheat on file format or size.
- Real and generated images are split 80/20 for the seen generator; unseen generators are used only for testing.
- Perturbations (JPEG q50, half resolution, blur) are applied at test time only.

## Data

Subset of TheKernel01/AIGC-Detection-Benchmark on Hugging Face (derived from Ekko-zn/AIGCDetectBenchmark). Cite it and check the license terms of the original sources.

## Limitations

(Write what you saw: unseen generators, heavy compression, real photos that look synthetic.)
