# Train Compact Fashion-MNIST Nodes and Benchmark on Device

## 1) Install dependencies

Use Python 3.10 for TensorFlow compatibility in this workspace.

```bash
py -3.10 -m venv .venv310
.venv310\Scripts\python.exe -m pip install --upgrade pip
.venv310\Scripts\python.exe -m pip install -r requirements.txt
```

Then use `.venv310\Scripts\python.exe` in the next steps.

## 2) Train Node A and Node B and export tiny TFLite models

From the project root:

```bash
.venv310\Scripts\python.exe train_fashion_mnist_nodes.py --epochs 8 --batch-size 128
```

This writes:

- `flutter_app/assets/models/model_a.tflite` (Node A, clean-trained)
- `flutter_app/assets/models/model_b.tflite` (Node B, augmentation-trained)

Both are exported with float16 quantization for edge-friendly size while keeping float input compatibility.

## 3) Run Flutter app on a real device

```bash
cd flutter_app
flutter pub get
flutter run
```

## 4) On-device benchmark inside the app

Use the **Benchmark Nodes** action in the app after selecting or drawing an input. It reports:

- Model file size (KB)
- Estimated tensor RAM lower bound (input + output bytes)
- Mean / p50 / p90 / max latency for Node A and Node B
- Whether fallback simulation is active

If fallback is active, model loading failed and benchmark reflects simulation, not real TFLite inference.
