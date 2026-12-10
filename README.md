# AI-generated image detector

Can a model tell real photos from AI-generated ones, and does it still work on generators it has never seen? Two detectors are compared: a classical one built on OpenCV forensic features (FFT spectrum, noise residual, error level analysis) with a random forest, and a fine-tuned ResNet18. Both train on real images and one generator (Stable Diffusion 1.4), then are tested on three unseen generators and on degraded images.

## Results

ROC AUC, real vs generator. Higher is better; 0.5 is random guessing.

(Paste `results_baseline.md` and `results_cnn.md` here, then write 3 to 4 sentences on what you found: where each model breaks, and what surprised you.)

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
