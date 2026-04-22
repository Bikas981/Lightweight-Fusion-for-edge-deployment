Place the following TensorFlow Lite files here:

- model_a.tflite
- model_b.tflite

Both models should accept a 28x28x1 float input tensor and return a 10-class probability vector.

You can generate compact float16 models directly from this repository by running:

python train_fashion_mnist_nodes.py --epochs 8 --batch-size 128

This command writes model_a.tflite and model_b.tflite into this folder by default.
