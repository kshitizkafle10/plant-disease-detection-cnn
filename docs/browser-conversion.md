# Browser conversion

I converted the trained TensorFlow SavedModel in `saved_models/2` to a TensorFlow.js graph model so the tomato-leaf CNN can run directly in a visitor's browser.

## Source model

- Input: RGB tomato-leaf image, `256 x 256 x 3`
- Output classes, in order:
  1. Early Blight
  2. Late Blight
  3. Healthy
- Architecture: six convolution and max-pooling blocks, followed by dense layers and a three-class softmax output.

## Conversion environment

- Python 3.11.14
- TensorFlow 2.19.0
- TensorFlow.js Converter 4.22.0
- Keras 2.19.0

The converter initially failed because its generated Protobuf code was newer than the installed Protobuf runtime. Installing Protobuf 6.33.6 allowed the converter to run. TensorFlow still printed dependency and `MessageFactory.GetPrototype` warnings, but conversion and verification completed successfully.

## Command

```bash
python3.11 -m venv .venv-conversion
source .venv-conversion/bin/activate
python -m pip install --upgrade pip
pip install tensorflow tensorflowjs pillow
pip install "protobuf==6.33.6" "setuptools<81"

mkdir -p converted-model
tensorflowjs_converter \
  --input_format=tf_saved_model \
  --output_format=tfjs_graph_model \
  saved_models/2 \
  converted-model
```

## Converted files

- `converted-model/model.json` — 20K
- `converted-model/group1-shard1of1.bin` — 720K

The browser loads this graph model with `tf.loadGraphModel`.

## Browser preprocessing

Resize or crop the uploaded RGB image to `256 x 256`, convert it to float32, add a batch dimension, and pass pixel values in the `0-255` range.

Do not divide by 255 again for this converted graph model. Rescaling is already represented inside the converted graph.

## Verification

I verified the converted model against one sample from each class using `scripts/verify-converted-model.mjs`:

```text
Converted graph model loaded
Early Blight: predicted Early Blight | 0.9245, 0.0754, 0.0001
Late Blight: predicted Late Blight | 0.0002, 0.9998, 0.0000
Healthy: predicted Healthy | 0.0000, 0.0007, 0.9993
```

All three samples were classified correctly after conversion. This is a conversion and class-order check, not a new accuracy evaluation.

## Limitation

This model only recognises the three tomato-leaf classes above. It is a portfolio demo, not a general plant-disease diagnosis tool or a substitute for expert advice.
