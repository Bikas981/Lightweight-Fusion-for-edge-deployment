import 'dart:developer' as developer;
import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

import '../app_models.dart';
import 'preprocessing.dart';

class ModelService {
  static const String modelAAsset = 'assets/models/model_a.tflite';
  static const String modelBAsset = 'assets/models/model_b.tflite';

  final PreprocessingService preprocessingService;

  Interpreter? _modelA;
  Interpreter? _modelB;
  bool _simulationFallback = false;
  String? _modelLoadError;

  ModelService({PreprocessingService? preprocessingService})
      : preprocessingService = preprocessingService ?? PreprocessingService();

  bool get isLoaded => _modelA != null && _modelB != null;
  bool get isRunningWithSimulationFallback => _simulationFallback;
  String? get modelLoadError => _modelLoadError;

  Future<void> loadModels() async {
    try {
      final options = InterpreterOptions()..threads = 2;

      _modelA = await Interpreter.fromAsset(modelAAsset, options: options);
      _modelB = await Interpreter.fromAsset(modelBAsset, options: options);
      _simulationFallback = false;
      _modelLoadError = null;

      developer.log('Loaded TFLite interpreters for Node A and Node B.', name: 'ModelService');
    } catch (error, stackTrace) {
      _modelA = null;
      _modelB = null;
      _simulationFallback = true;
      _modelLoadError = '$error';

      developer.log(
        'Failed to load TFLite models. Running in simulated fallback mode. Error: $error',
        name: 'ModelService',
        error: error,
        stackTrace: stackTrace,
      );
    }
  }

  // New explicit APIs requested for node-specific real inference.
  Future<PredictionResult> runModelA(InputSample sample) {
    return _runNodeInference(
      interpreter: _modelA,
      sample: sample,
      preprocessingMode: 'clean',
      nodeName: 'Node A',
      matrixBuilder: preprocessingService.preprocessNodeA,
    );
  }

  Future<PredictionResult> runModelB(InputSample sample) {
    return _runNodeInference(
      interpreter: _modelB,
      sample: sample,
      preprocessingMode: 'augmented',
      nodeName: 'Node B',
      matrixBuilder: preprocessingService.preprocessNodeB,
    );
  }

  // Backward-compatible methods used by home_screen.dart.
  Future<PredictionResult> runNodeA(InputSample sample) {
    return runModelA(sample);
  }

  Future<PredictionResult> runNodeB(InputSample sample) {
    return runModelB(sample);
  }

  Future<List<ModelBenchmarkResult>> benchmarkModels({
    required InputSample sample,
    int warmupRuns = 5,
    int timedRuns = 25,
  }) async {
    final nodeA = await _benchmarkNode(
      nodeName: 'Node A',
      assetPath: modelAAsset,
      interpreter: _modelA,
      sample: sample,
      runner: runNodeA,
      warmupRuns: warmupRuns,
      timedRuns: timedRuns,
    );

    final nodeB = await _benchmarkNode(
      nodeName: 'Node B',
      assetPath: modelBAsset,
      interpreter: _modelB,
      sample: sample,
      runner: runNodeB,
      warmupRuns: warmupRuns,
      timedRuns: timedRuns,
    );

    return <ModelBenchmarkResult>[nodeA, nodeB];
  }

  Future<ModelBenchmarkResult> _benchmarkNode({
    required String nodeName,
    required String assetPath,
    required Interpreter? interpreter,
    required InputSample sample,
    required Future<PredictionResult> Function(InputSample sample) runner,
    required int warmupRuns,
    required int timedRuns,
  }) async {
    final modelSizeBytes = await _readModelSize(assetPath);
    final estimatedTensorRamBytes = _estimateTensorBytes(interpreter);

    for (var i = 0; i < warmupRuns; i++) {
      await runner(sample);
    }

    final samples = <double>[];
    for (var i = 0; i < timedRuns; i++) {
      final sw = Stopwatch()..start();
      await runner(sample);
      sw.stop();
      samples.add(sw.elapsedMicroseconds / 1000.0);
    }

    samples.sort();

    return ModelBenchmarkResult(
      nodeName: nodeName,
      usedFallback: _simulationFallback || interpreter == null,
      modelSizeBytes: modelSizeBytes,
      estimatedTensorRamBytes: estimatedTensorRamBytes,
      warmupRuns: warmupRuns,
      timedRuns: timedRuns,
      meanLatencyMs: _mean(samples),
      p50LatencyMs: _percentile(samples, 0.50),
      p90LatencyMs: _percentile(samples, 0.90),
      maxLatencyMs: samples.isEmpty ? 0.0 : samples.last,
    );
  }

  Future<PredictionResult> _runNodeInference({
    required Interpreter? interpreter,
    required InputSample sample,
    required String preprocessingMode,
    required String nodeName,
    required List<List<double>> Function(InputSample sample) matrixBuilder,
  }) async {
    final matrix = matrixBuilder(sample);

    // Preprocessing already returns values in [0, 1].
    // This converts to the model's expected shape [1, 28, 28, 1].
    final input = preprocessingService.toModelInput(matrix);

    if (_simulationFallback || interpreter == null) {
      final logits = _syntheticLogits(matrix, isAugmented: preprocessingMode == 'augmented');
      final probabilities = _softmax(logits);
      final predictedIndex = _argMax(probabilities);
      final label = _labelForIndex(predictedIndex);

      developer.log(
        '$nodeName fallback output => class: $label, confidence: ${(probabilities[predictedIndex] * 100).toStringAsFixed(2)}%',
        name: nodeName,
      );

      return PredictionResult(
        nodeName: nodeName,
        classIndex: predictedIndex,
        label: label,
        confidence: probabilities[predictedIndex],
        probabilities: probabilities,
        inferenceTimeMs: 0,
        preprocessingMode: '$preprocessingMode (fallback)',
      );
    }

    final outputLength = _outputClassCount(interpreter);
    final output = List<List<double>>.generate(1, (_) => List<double>.filled(outputLength, 0.0));

    final stopwatch = Stopwatch()..start();
    interpreter.run(input, output);
    stopwatch.stop();

    final probabilities = _asProbabilities(output.first);
    final predictedIndex = _argMax(probabilities);
    final label = _labelForIndex(predictedIndex);
    final confidence = probabilities[predictedIndex];

    developer.log(
      '$nodeName output => class: $label, confidence: ${(confidence * 100).toStringAsFixed(2)}%, '
      'time: ${stopwatch.elapsedMilliseconds} ms',
      name: nodeName,
    );
    developer.log('$nodeName probabilities: $probabilities', name: nodeName);

    return PredictionResult(
      nodeName: nodeName,
      classIndex: predictedIndex,
      label: label,
      confidence: confidence,
      probabilities: probabilities,
      inferenceTimeMs: stopwatch.elapsedMilliseconds,
      preprocessingMode: preprocessingMode,
    );
  }

  int _outputClassCount(Interpreter interpreter) {
    final shape = interpreter.getOutputTensor(0).shape;
    if (shape.isEmpty) {
      return PreprocessingService.classLabels.length;
    }
    return shape.last;
  }

  Future<int> _readModelSize(String assetPath) async {
    try {
      final data = await rootBundle.load(assetPath);
      return data.lengthInBytes;
    } catch (_) {
      return 0;
    }
  }

  int _estimateTensorBytes(Interpreter? interpreter) {
    if (interpreter == null) {
      return 28 * 28 * 4 + PreprocessingService.classLabels.length * 4;
    }

    try {
      final input = interpreter.getInputTensor(0);
      final output = interpreter.getOutputTensor(0);
      return _tensorBytes(input) + _tensorBytes(output);
    } catch (_) {
      return 28 * 28 * 4 + PreprocessingService.classLabels.length * 4;
    }
  }

  int _tensorBytes(Tensor tensor) {
    final count = tensor.shape.fold<int>(1, (acc, dim) => acc * max(1, dim));
    return count * _bytesPerType(tensor.type);
  }

  int _bytesPerType(TensorType type) {
    switch (type) {
      case TensorType.float32:
        return 4;
      case TensorType.float16:
        return 2;
      case TensorType.int32:
        return 4;
      case TensorType.int16:
        return 2;
      case TensorType.int8:
      case TensorType.uint8:
      case TensorType.boolean:
        return 1;
      default:
        return 4;
    }
  }

  double _mean(List<double> values) {
    if (values.isEmpty) {
      return 0.0;
    }
    final sum = values.fold<double>(0.0, (acc, item) => acc + item);
    return sum / values.length;
  }

  double _percentile(List<double> sortedValues, double percentile) {
    if (sortedValues.isEmpty) {
      return 0.0;
    }
    final index = (percentile * (sortedValues.length - 1)).round();
    return sortedValues[index];
  }

  String _labelForIndex(int index) {
    if (index >= 0 && index < PreprocessingService.classLabels.length) {
      return PreprocessingService.classLabels[index];
    }
    return 'Class $index';
  }

  // Converts raw model outputs to probabilities.
  // If output already looks like probabilities, it is normalized and returned.
  // If output looks like logits, softmax is applied.
  List<double> _asProbabilities(List<double> values) {
    final allInRange = values.every((value) => value >= 0.0 && value <= 1.0);
    final total = values.fold<double>(0.0, (sum, value) => sum + value);
    final looksLikeProbability = allInRange && total > 0.95 && total < 1.05;

    if (looksLikeProbability) {
      return values.map((value) => value / total).toList(growable: false);
    }

    return _softmax(values);
  }

  // Example softmax implementation for converting logits into probabilities.
  List<double> _softmax(List<double> values) {
    if (values.isEmpty) {
      return const <double>[];
    }

    final total = values.fold<double>(0.0, (sum, value) => sum + value);
    final hasNegative = values.any((value) => value < 0.0);

    if (total > 0.0 && !hasNegative) {
      return values.map((value) => value / total).toList(growable: false);
    }

    final maxValue = values.reduce((a, b) => a > b ? a : b);
    final expValues = values.map((value) => exp(value - maxValue)).toList(growable: false);
    final expTotal = expValues.fold<double>(0.0, (sum, value) => sum + value);
    return expValues.map((value) => value / expTotal).toList(growable: false);
  }

  // Fallback-only logits: deterministic and image-dependent so outputs are not flat.
  List<double> _syntheticLogits(List<List<double>> matrix, {required bool isAugmented}) {
    final size = matrix.length;
    double sum = 0.0;
    double xMoment = 0.0;
    double yMoment = 0.0;
    double edgeMass = 0.0;
    double centerMass = 0.0;

    for (var y = 0; y < size; y++) {
      for (var x = 0; x < size; x++) {
        final value = matrix[y][x];
        sum += value;
        xMoment += x * value;
        yMoment += y * value;

        final isEdge = x < 4 || y < 4 || x > size - 5 || y > size - 5;
        if (isEdge) {
          edgeMass += value;
        } else {
          centerMass += value;
        }
      }
    }

    final safeSum = max(sum, 1e-6);
    final mean = sum / (size * size);
    final cx = xMoment / safeSum / size;
    final cy = yMoment / safeSum / size;
    final edgeRatio = edgeMass / safeSum;
    final centerRatio = centerMass / safeSum;

    final nodeBias = isAugmented ? -0.02 : 0.02;

    return <double>[
      2.1 * mean + 1.2 * (1.0 - cy) + nodeBias,
      1.9 * mean + 1.4 * cy + 0.1,
      1.6 * centerRatio + 0.6 * (1.0 - edgeRatio),
      1.7 * centerRatio + 0.8 * cy,
      1.5 * edgeRatio + 0.7 * (1.0 - cy),
      1.4 * edgeRatio + 0.8 * (1.0 - cx),
      1.3 * edgeRatio + 0.9 * cx,
      1.2 * edgeRatio + 0.9 * cy,
      1.8 * centerRatio + 0.6 * (1.0 - (cx - 0.5).abs() * 2),
      1.5 * edgeRatio + 1.0 * cy,
    ];
  }

  int _argMax(List<double> values) {
    var bestIndex = 0;
    var bestValue = values.first;
    for (var index = 1; index < values.length; index++) {
      if (values[index] > bestValue) {
        bestValue = values[index];
        bestIndex = index;
      }
    }
    return bestIndex;
  }
}
