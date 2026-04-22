import 'dart:typed_data';

enum FusionStrategy {
  average,
  weighted,
  confidenceBased,
}

class InputSample {
  final Uint8List? imageBytes;
  final List<List<double>>? canvasPixels;

  const InputSample({
    this.imageBytes,
    this.canvasPixels,
  });

  bool get hasImageBytes => imageBytes != null;
  bool get hasCanvasPixels => canvasPixels != null;
}

class PredictionResult {
  final String nodeName;
  final int classIndex;
  final String label;
  final double confidence;
  final List<double> probabilities;
  final int inferenceTimeMs;
  final String preprocessingMode;

  const PredictionResult({
    required this.nodeName,
    required this.classIndex,
    required this.label,
    required this.confidence,
    required this.probabilities,
    required this.inferenceTimeMs,
    required this.preprocessingMode,
  });
}

class FusionResult {
  final FusionStrategy strategy;
  final int classIndex;
  final String label;
  final double confidence;
  final List<double> probabilities;
  final int fusionTimeMs;
  final Map<String, double> weights;
  final List<String> debugSteps;

  const FusionResult({
    required this.strategy,
    required this.classIndex,
    required this.label,
    required this.confidence,
    required this.probabilities,
    required this.fusionTimeMs,
    required this.weights,
    required this.debugSteps,
  });
}

class ModelBenchmarkResult {
  final String nodeName;
  final bool usedFallback;
  final int modelSizeBytes;
  final int estimatedTensorRamBytes;
  final int warmupRuns;
  final int timedRuns;
  final double meanLatencyMs;
  final double p50LatencyMs;
  final double p90LatencyMs;
  final double maxLatencyMs;

  const ModelBenchmarkResult({
    required this.nodeName,
    required this.usedFallback,
    required this.modelSizeBytes,
    required this.estimatedTensorRamBytes,
    required this.warmupRuns,
    required this.timedRuns,
    required this.meanLatencyMs,
    required this.p50LatencyMs,
    required this.p90LatencyMs,
    required this.maxLatencyMs,
  });

  String get modelSizeLabel => '${(modelSizeBytes / 1024.0).toStringAsFixed(1)} KB';

  String get ramEstimateLabel => '${(estimatedTensorRamBytes / 1024.0).toStringAsFixed(1)} KB';
}
