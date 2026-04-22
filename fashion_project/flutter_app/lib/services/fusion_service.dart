import 'dart:developer' as developer;
import 'dart:math';

import '../app_models.dart';
import 'preprocessing.dart';

class FusionService {
  FusionResult averageFusion(PredictionResult nodeA, PredictionResult nodeB) {
    return _fuse(
      strategy: FusionStrategy.average,
      nodeA: nodeA,
      nodeB: nodeB,
      weightA: 0.5,
      weightB: 0.5,
      notes: const <String>[
        'Average fusion computes the arithmetic mean of both probability vectors.',
      ],
    );
  }

  FusionResult weightedFusion(
    PredictionResult nodeA,
    PredictionResult nodeB, {
    double weightA = 0.6,
    double weightB = 0.4,
  }) {
    final normalized = _normalizeWeights(weightA, weightB);

    return _fuse(
      strategy: FusionStrategy.weighted,
      nodeA: nodeA,
      nodeB: nodeB,
      weightA: normalized.$1,
      weightB: normalized.$2,
      notes: <String>[
        'Weighted fusion uses configurable weights for the two simulated nodes.',
        'Normalized weights: Node A=${normalized.$1.toStringAsFixed(2)}, Node B=${normalized.$2.toStringAsFixed(2)}.',
      ],
    );
  }

  FusionResult confidenceBasedFusion(PredictionResult nodeA, PredictionResult nodeB) {
    final totalConfidence = nodeA.confidence + nodeB.confidence;
    final weightA = totalConfidence == 0 ? 0.5 : nodeA.confidence / totalConfidence;
    final weightB = totalConfidence == 0 ? 0.5 : nodeB.confidence / totalConfidence;

    return _fuse(
      strategy: FusionStrategy.confidenceBased,
      nodeA: nodeA,
      nodeB: nodeB,
      weightA: weightA,
      weightB: weightB,
      notes: <String>[
        'Confidence-based fusion assigns higher influence to the model with stronger confidence.',
        'Node A confidence=${(nodeA.confidence * 100).toStringAsFixed(2)}%, Node B confidence=${(nodeB.confidence * 100).toStringAsFixed(2)}%.',
      ],
    );
  }

  FusionResult _fuse({
    required FusionStrategy strategy,
    required PredictionResult nodeA,
    required PredictionResult nodeB,
    required double weightA,
    required double weightB,
    required List<String> notes,
  }) {
    final stopwatch = Stopwatch()..start();

    if (nodeA.probabilities.length != nodeB.probabilities.length) {
      throw StateError('Fusion requires both nodes to output the same number of classes.');
    }

    final fused = List<double>.generate(nodeA.probabilities.length, (index) {
      return (nodeA.probabilities[index] * weightA) + (nodeB.probabilities[index] * weightB);
    }, growable: false);

    final normalized = _normalize(fused);
    final classIndex = _argMax(normalized);
    final label = PreprocessingService.classLabels[classIndex];
    final confidence = normalized[classIndex];

    stopwatch.stop();

    final debugSteps = <String>[
      'Node A prediction: ${nodeA.label} ${(nodeA.confidence * 100).toStringAsFixed(2)}%',
      'Node B prediction: ${nodeB.label} ${(nodeB.confidence * 100).toStringAsFixed(2)}%',
      ...notes,
      'Fused prediction: $label ${(confidence * 100).toStringAsFixed(2)}%',
    ];

    developer.log('Fusion $strategy -> $label (${(confidence * 100).toStringAsFixed(2)}%)', name: 'FusionService');
    developer.log('Fusion probabilities: $normalized', name: 'FusionService');

    return FusionResult(
      strategy: strategy,
      classIndex: classIndex,
      label: label,
      confidence: confidence,
      probabilities: normalized,
      fusionTimeMs: stopwatch.elapsedMilliseconds,
      weights: <String, double>{'nodeA': weightA, 'nodeB': weightB},
      debugSteps: debugSteps,
    );
  }

  (double, double) _normalizeWeights(double weightA, double weightB) {
    final sum = max(weightA + weightB, 0.000001);
    return (weightA / sum, weightB / sum);
  }

  List<double> _normalize(List<double> probabilities) {
    final total = probabilities.fold<double>(0.0, (sum, value) => sum + value);
    if (total <= 0.0) {
      final uniform = 1.0 / probabilities.length;
      return List<double>.filled(probabilities.length, uniform, growable: false);
    }
    return probabilities.map((value) => value / total).toList(growable: false);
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
