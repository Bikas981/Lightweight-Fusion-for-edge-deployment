import 'dart:math';
import 'dart:typed_data';

import 'package:image/image.dart' as img;

import '../app_models.dart';

class PreprocessingService {
  static const int inputSize = 28;

  static const List<String> classLabels = <String>[
    'T-shirt/top',
    'Trouser',
    'Pullover',
    'Dress',
    'Coat',
    'Sandal',
    'Shirt',
    'Sneaker',
    'Bag',
    'Ankle boot',
  ];

  final Random _random = Random(2026);

  List<List<double>> preprocessNodeA(InputSample sample) {
    final base = _baseMatrix(sample);
    return _clampMatrix(base);
  }

  List<List<double>> preprocessNodeB(InputSample sample) {
    final base = _baseMatrix(sample);
    final rotated = _rotate(base, 8.0);
    final noisy = _addNoise(rotated, sigma: 0.08);
    final blurred = _blur(noisy);
    return _clampMatrix(blurred);
  }

  List<List<List<List<double>>>> toModelInput(List<List<double>> matrix) {
    return <List<List<List<double>>>>[
      List<List<List<double>>>.generate(inputSize, (row) {
        return List<List<double>>.generate(inputSize, (col) {
          return <double>[matrix[row][col]];
        }, growable: false);
      }, growable: false),
    ];
  }

  List<List<double>> _baseMatrix(InputSample sample) {
    if (sample.canvasPixels != null) {
      return _normalizeCanvas(sample.canvasPixels!);
    }

    if (sample.imageBytes != null) {
      return _fromImageBytes(sample.imageBytes!);
    }

    throw StateError('No image source was supplied.');
  }

  List<List<double>> _fromImageBytes(Uint8List bytes) {
    final decoded = img.decodeImage(bytes);
    if (decoded == null) {
      throw StateError('Unable to decode the selected image.');
    }

    final resized = img.copyResize(
      img.grayscale(decoded),
      width: inputSize,
      height: inputSize,
      interpolation: img.Interpolation.average,
    );

    return List<List<double>>.generate(inputSize, (row) {
      return List<double>.generate(inputSize, (col) {
        final pixel = resized.getPixel(col, row);
        final luminance = ((pixel.r + pixel.g + pixel.b) / 3.0) / 255.0;
        return luminance;
      });
    });
  }

  List<List<double>> _normalizeCanvas(List<List<double>> pixels) {
    if (pixels.length != inputSize || pixels.any((row) => row.length != inputSize)) {
      throw StateError('Canvas pixels must be a 28x28 matrix.');
    }

    return List<List<double>>.generate(inputSize, (row) {
      return List<double>.generate(inputSize, (col) {
        return pixels[row][col].clamp(0.0, 1.0).toDouble();
      });
    });
  }

  List<List<double>> _rotate(List<List<double>> matrix, double degrees) {
    final radians = degrees * pi / 180.0;
    final cosA = cos(radians);
    final sinA = sin(radians);
    const center = (inputSize - 1) / 2.0;

    return List<List<double>>.generate(inputSize, (y) {
      return List<double>.generate(inputSize, (x) {
        final dx = x - center;
        final dy = y - center;
        final sourceX = dx * cosA + dy * sinA + center;
        final sourceY = -dx * sinA + dy * cosA + center;
        return _bilinearSample(matrix, sourceX, sourceY);
      });
    });
  }

  List<List<double>> _addNoise(List<List<double>> matrix, {required double sigma}) {
    return List<List<double>>.generate(inputSize, (row) {
      return List<double>.generate(inputSize, (col) {
        final noise = _gaussianNoise() * sigma;
        return matrix[row][col] + noise;
      });
    });
  }

  List<List<double>> _blur(List<List<double>> matrix) {
    const kernel = <List<double>>[
      <double>[1 / 9, 1 / 9, 1 / 9],
      <double>[1 / 9, 1 / 9, 1 / 9],
      <double>[1 / 9, 1 / 9, 1 / 9],
    ];

    return List<List<double>>.generate(inputSize, (row) {
      return List<double>.generate(inputSize, (col) {
        double total = 0.0;
        for (var dy = -1; dy <= 1; dy++) {
          for (var dx = -1; dx <= 1; dx++) {
            final sampleRow = (row + dy).clamp(0, inputSize - 1).toInt();
            final sampleCol = (col + dx).clamp(0, inputSize - 1).toInt();
            total += matrix[sampleRow][sampleCol] * kernel[dy + 1][dx + 1];
          }
        }
        return total;
      });
    });
  }

  List<List<double>> _clampMatrix(List<List<double>> matrix) {
    return List<List<double>>.generate(inputSize, (row) {
      return List<double>.generate(inputSize, (col) {
        return matrix[row][col].clamp(0.0, 1.0).toDouble();
      });
    });
  }

  double _bilinearSample(List<List<double>> matrix, double x, double y) {
    if (x < 0 || y < 0 || x > inputSize - 1 || y > inputSize - 1) {
      return 0.0;
    }

    final x0 = x.floor();
    final x1 = min(x0 + 1, inputSize - 1);
    final y0 = y.floor();
    final y1 = min(y0 + 1, inputSize - 1);

    final dx = x - x0;
    final dy = y - y0;

    final top = matrix[y0][x0] * (1 - dx) + matrix[y0][x1] * dx;
    final bottom = matrix[y1][x0] * (1 - dx) + matrix[y1][x1] * dx;
    return top * (1 - dy) + bottom * dy;
  }

  double _gaussianNoise() {
    final u1 = _random.nextDouble().clamp(0.000001, 0.999999);
    final u2 = _random.nextDouble();
    return sqrt(-2.0 * log(u1)) * cos(2.0 * pi * u2);
  }
}
