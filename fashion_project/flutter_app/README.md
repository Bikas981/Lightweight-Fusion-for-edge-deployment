# Fashion Edge Fusion Flutter App

This Flutter app demonstrates a local, edge-friendly two-node pipeline for Fashion MNIST-style inputs.

## What it does

- Upload an image or draw one on the canvas
- Run Node A on clean preprocessing
- Run Node B on augmented preprocessing
- Fuse both probability vectors locally with:
  - average fusion
  - weighted fusion
  - confidence-based fusion

## Required model files

Place these files under `assets/models/`:

- `model_a.tflite`
- `model_b.tflite`

Both models should take a `28x28x1` float input tensor and output 10 class probabilities.

## Run

From the `flutter_app` folder:

```bash
flutter pub get
flutter run
```

If you are using an Android or iOS device, make sure `image_picker` has the required platform permissions.
