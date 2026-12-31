# Plant Disease CNN

A convolutional neural network that classifies tomato-leaf images as **Early Blight**, **Late Blight** or **Healthy**.

**[Try the live browser demo](https://kshitizkafle.uk/work/plant-disease-cnn/demo/)**

The demo runs entirely in the visitor's browser using TensorFlow.js. Uploaded images are processed locally and are not sent to a server.

## About the project

This was my final-year project. I trained the model in TensorFlow/Keras and originally served it locally through a FastAPI backend. I later converted the saved TensorFlow model to a TensorFlow.js graph model so anyone can try it directly from my portfolio without running a Python backend.

For reliable inference, use one clear, good-quality image containing a single tomato leaf. Low-resolution images or images containing multiple leaves may reduce classification accuracy.

## Dataset

The model was trained on 4,500 labelled tomato-leaf images from Kaggle:

| Class | Images |
| --- | ---: |
| Early Blight | 1,000 |
| Late Blight | 1,909 |
| Healthy | 1,591 |

Images were resized to `256 × 256`, rescaled, and augmented with flips and rotations during training.

## Model

- Input: RGB image, `256 × 256 × 3`
- Six convolution and max-pooling blocks
- Dense layers
- Three-class softmax output
- Output classes, in order:
  1. Early Blight
  2. Late Blight
  3. Healthy

The training process is available in [`training/training.ipynb`](training/training.ipynb), and the saved TensorFlow model used for conversion is in [`saved_models/2`](saved_models/2).

## Browser conversion

I converted the TensorFlow SavedModel to a TensorFlow.js graph model using the official TensorFlow.js converter:

```bash
tensorflowjs_converter \
  --input_format=tf_saved_model \
  --output_format=tfjs_graph_model \
  saved_models/2 \
  converted-model
```

The converted files are in [`converted-model`](converted-model). The browser loads the model with `tf.loadGraphModel()` and runs inference with `model.execute()`.

Browser preprocessing resizes or crops the image to `256 × 256`, converts it to float32, adds a batch dimension, and passes RGB pixel values in the `0–255` range. The values are not divided by 255 again because rescaling is already represented inside the converted graph.

The conversion environment, Protobuf version fix, preprocessing details and verification results are documented in [`docs/browser-conversion.md`](docs/browser-conversion.md).

## Verification

After conversion, I verified the TensorFlow.js model against one sample from each class using [`scripts/verify-converted-model.mjs`](scripts/verify-converted-model.mjs):

```text
Converted graph model loaded
Early Blight: predicted Early Blight | 0.9245, 0.0754, 0.0001
Late Blight: predicted Late Blight | 0.0002, 0.9998, 0.0000
Healthy: predicted Healthy | 0.0000, 0.0007, 0.9993
```

All three samples were classified correctly after conversion. This was a conversion and class-order check, not a new accuracy evaluation.

## Repository structure

```text
.
├── api/                  # Original FastAPI backend
├── converted-model/      # TensorFlow.js graph model
├── docs/                 # Browser-conversion documentation
├── saved_models/         # Saved TensorFlow models
├── scripts/              # Converted-model verification script
└── training/             # Training notebook and dataset folders
```

## Original FastAPI backend

The original local API is in [`api/main.py`](api/main.py). It loads `saved_models/2` and exposes:

- `GET /ping`
- `POST /predict`

The API requirements in this repository are from the original project environment and may need updating for current Python and TensorFlow versions. The live portfolio demo does not use this backend.

## Limitations

This model only recognises the three tomato-leaf classes it was trained on. Lighting, background, leaf angle and diseases outside those classes can affect the result. It is a portfolio demo, not a general plant-disease diagnosis tool or a substitute for expert advice.

## Portfolio

More of my projects are available at [kshitizkafle.uk](https://kshitizkafle.uk).
