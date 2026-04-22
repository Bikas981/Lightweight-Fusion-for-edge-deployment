import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import 'app_models.dart';
import 'services/fusion_service.dart';
import 'services/model_service.dart';
import 'services/preprocessing.dart';
import 'widgets/sketch_pad.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  final GlobalKey<SketchPadState> _sketchPadKey = GlobalKey<SketchPadState>();
  final ModelService _modelService = ModelService();
  final FusionService _fusionService = FusionService();
  final ImagePicker _imagePicker = ImagePicker();

  Uint8List? _uploadedImageBytes;
  String? _uploadedImageName;
  PredictionResult? _nodeAResult;
  PredictionResult? _nodeBResult;
  FusionResult? _fusionResult;
  List<ModelBenchmarkResult>? _benchmarkResults;
  FusionStrategy _selectedStrategy = FusionStrategy.average;
  double _weightA = 0.6;
  bool _isBootstrapping = true;
  bool _isRunning = false;
  String? _statusMessage;
  final List<String> _logs = <String>[];

  @override
  void initState() {
    super.initState();
    _bootstrap();
  }

  Future<void> _bootstrap() async {
    try {
      await _modelService.loadModels();
      if (_modelService.isRunningWithSimulationFallback) {
        final reason = _modelService.modelLoadError ?? 'Unknown model load error.';
        _addLog('Models could not be loaded. Running in simulation fallback mode.');
        _addLog('Model load error: $reason');
        _statusMessage = 'Simulation mode active: replace assets/models/model_a.tflite and model_b.tflite with valid models for real inference.';
      } else {
        _addLog('Models loaded locally for Node A and Node B.');
      }
      setState(() {
        _isBootstrapping = false;
      });
    } catch (error) {
      setState(() {
        _isBootstrapping = false;
        _statusMessage = 'Failed to load models: $error';
      });
    }
  }

  Future<void> _pickImage() async {
    final file = await _imagePicker.pickImage(source: ImageSource.gallery, imageQuality: 100);
    if (file == null) {
      return;
    }

    final bytes = await file.readAsBytes();
    setState(() {
      _uploadedImageBytes = bytes;
      _uploadedImageName = file.name;
      _nodeAResult = null;
      _nodeBResult = null;
      _fusionResult = null;
      _benchmarkResults = null;
      _statusMessage = 'Using uploaded image: ${file.name}';
    });
    _addLog('Uploaded image selected: ${file.name}');
  }

  void _clearUploadedImage() {
    setState(() {
      _uploadedImageBytes = null;
      _uploadedImageName = null;
      _nodeAResult = null;
      _nodeBResult = null;
      _fusionResult = null;
      _benchmarkResults = null;
      _statusMessage = 'Upload cleared. You can draw a new input on the canvas.';
    });
    _addLog('Uploaded image cleared.');
  }

  void _clearCanvas() {
    _sketchPadKey.currentState?.clear();
    setState(() {
      _nodeAResult = null;
      _nodeBResult = null;
      _fusionResult = null;
      _benchmarkResults = null;
      _statusMessage = 'Canvas cleared.';
    });
    _addLog('Drawing canvas cleared.');
  }

  InputSample? _buildSample() {
    if (_uploadedImageBytes != null) {
      return InputSample(imageBytes: _uploadedImageBytes);
    }

    final sketchState = _sketchPadKey.currentState;
    if (sketchState != null && sketchState.hasInk) {
      return InputSample(canvasPixels: sketchState.exportMatrix());
    }

    return null;
  }

  Future<void> _runNodeA() async {
    final sample = _buildSample();
    if (sample == null) {
      _setStatus('Provide an uploaded image or draw on the canvas first.');
      return;
    }

    setState(() {
      _isRunning = true;
      _statusMessage = 'Running Node A on clean input...';
    });

    try {
      final result = await _modelService.runNodeA(sample);
      setState(() {
        _nodeAResult = result;
        _fusionResult = null;
        _benchmarkResults = null;
        _statusMessage = 'Node A finished with ${result.label}.';
      });
      _addLog('Node A => ${result.label} (${_percent(result.confidence)}) in ${result.inferenceTimeMs} ms');
    } catch (error) {
      _setStatus('Node A failed: $error');
    } finally {
      if (mounted) {
        setState(() {
          _isRunning = false;
        });
      }
    }
  }

  Future<void> _runNodeB() async {
    final sample = _buildSample();
    if (sample == null) {
      _setStatus('Provide an uploaded image or draw on the canvas first.');
      return;
    }

    setState(() {
      _isRunning = true;
      _statusMessage = 'Running Node B with augmentation...';
    });

    try {
      final result = await _modelService.runNodeB(sample);
      setState(() {
        _nodeBResult = result;
        _fusionResult = null;
        _benchmarkResults = null;
        _statusMessage = 'Node B finished with ${result.label}.';
      });
      _addLog('Node B => ${result.label} (${_percent(result.confidence)}) in ${result.inferenceTimeMs} ms');
    } catch (error) {
      _setStatus('Node B failed: $error');
    } finally {
      if (mounted) {
        setState(() {
          _isRunning = false;
        });
      }
    }
  }

  Future<void> _runBenchmark() async {
    final sample = _buildSample();
    if (sample == null) {
      _setStatus('Provide an uploaded image or draw on the canvas first.');
      return;
    }

    setState(() {
      _isRunning = true;
      _statusMessage = 'Benchmarking Node A and Node B on-device...';
    });

    try {
      final results = await _modelService.benchmarkModels(
        sample: sample,
        warmupRuns: 5,
        timedRuns: 20,
      );

      setState(() {
        _benchmarkResults = results;
        _statusMessage = 'Benchmark complete. Review metrics below.';
      });

      for (final result in results) {
        _addLog(
          '${result.nodeName} benchmark => mean ${result.meanLatencyMs.toStringAsFixed(2)} ms, '
          'p90 ${result.p90LatencyMs.toStringAsFixed(2)} ms, model ${result.modelSizeLabel}, '
          'RAM est ${result.ramEstimateLabel}${result.usedFallback ? ' (fallback)' : ''}',
        );
      }
    } catch (error) {
      _setStatus('Benchmark failed: $error');
    } finally {
      if (mounted) {
        setState(() {
          _isRunning = false;
        });
      }
    }
  }

  Future<void> _fuseResults() async {
    final nodeA = _nodeAResult;
    final nodeB = _nodeBResult;
    if (nodeA == null || nodeB == null) {
      _setStatus('Run both Node A and Node B before fusing.');
      return;
    }

    setState(() {
      _isRunning = true;
      _statusMessage = 'Fusing node outputs locally...';
    });

    try {
      late final FusionResult result;
      switch (_selectedStrategy) {
        case FusionStrategy.average:
          result = _fusionService.averageFusion(nodeA, nodeB);
          break;
        case FusionStrategy.weighted:
          result = _fusionService.weightedFusion(nodeA, nodeB, weightA: _weightA, weightB: 1 - _weightA);
          break;
        case FusionStrategy.confidenceBased:
          result = _fusionService.confidenceBasedFusion(nodeA, nodeB);
          break;
      }

      setState(() {
        _fusionResult = result;
        _statusMessage = 'Fusion complete: ${result.label}.';
      });
      _addLog('Fusion => ${result.label} (${_percent(result.confidence)}) using ${_strategyLabel(_selectedStrategy)} fusion in ${result.fusionTimeMs} ms');
    } catch (error) {
      _setStatus('Fusion failed: $error');
    } finally {
      if (mounted) {
        setState(() {
          _isRunning = false;
        });
      }
    }
  }

  void _setStatus(String message) {
    setState(() {
      _statusMessage = message;
    });
    _addLog(message);
  }

  void _addLog(String message) {
    setState(() {
      _logs.insert(0, '[${TimeOfDay.now().format(context)}] $message');
      if (_logs.length > 20) {
        _logs.removeLast();
      }
    });
  }

  String _percent(double value) => '${(value * 100).toStringAsFixed(1)}%';

  String _strategyLabel(FusionStrategy strategy) {
    switch (strategy) {
      case FusionStrategy.average:
        return 'Average';
      case FusionStrategy.weighted:
        return 'Weighted';
      case FusionStrategy.confidenceBased:
        return 'Confidence-based';
    }
  }

  @override
  Widget build(BuildContext context) {
    if (_isBootstrapping) {
      return const Scaffold(
        body: Center(
          child: CircularProgressIndicator(),
        ),
      );
    }

    return Scaffold(
      backgroundColor: const Color(0xFF08111F),
      body: SafeArea(
        child: SingleChildScrollView(
          padding: const EdgeInsets.all(20),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: <Widget>[
              _buildHero(),
              const SizedBox(height: 20),
              if (_statusMessage != null) _buildStatusBanner(_statusMessage!),
              const SizedBox(height: 16),
              LayoutBuilder(
                builder: (context, constraints) {
                  final wide = constraints.maxWidth >= 980;
                  final controls = <Widget>[
                    _buildInputCard(),
                    const SizedBox(height: 16),
                    _buildNodeControls(),
                    const SizedBox(height: 16),
                    _buildFusionControls(),
                  ];

                  if (wide) {
                    return Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: <Widget>[
                        Expanded(flex: 5, child: Column(children: controls)),
                        const SizedBox(width: 16),
                        Expanded(flex: 4, child: _buildResultsPanel()),
                      ],
                    );
                  }

                  return Column(
                    children: <Widget>[
                      ...controls,
                      const SizedBox(height: 16),
                      _buildResultsPanel(),
                    ],
                  );
                },
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildHero() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(24),
      decoration: BoxDecoration(
        gradient: const LinearGradient(
          colors: <Color>[Color(0xFF102A43), Color(0xFF1E3A8A), Color(0xFF0891B2)],
          begin: Alignment.topLeft,
          end: Alignment.bottomRight,
        ),
        borderRadius: BorderRadius.circular(24),
        boxShadow: const <BoxShadow>[
          BoxShadow(color: Color(0x55000000), blurRadius: 28, offset: Offset(0, 16)),
        ],
      ),
      child: const Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(
            'Lightweight Fusion for Edge Deployment using Fashion MNIST',
            style: TextStyle(
              color: Colors.white,
              fontSize: 28,
              fontWeight: FontWeight.w800,
              height: 1.1,
            ),
          ),
          SizedBox(height: 10),
          Text(
            'Simulated two-node preprocessing, local TFLite inference, and lightweight fusion all on-device.',
            style: TextStyle(
              color: Color(0xFFD1E8FF),
              fontSize: 15,
              height: 1.4,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildStatusBanner(String text) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 14),
      decoration: BoxDecoration(
        color: const Color(0xFF0F172A),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0xFF334155)),
      ),
      child: Text(
        text,
        style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w600),
      ),
    );
  }

  Widget _buildInputCard() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(18),
      decoration: _panelDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const Text(
            'Input Source',
            style: TextStyle(color: Colors.white, fontSize: 20, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 8),
          const Text(
            'Upload a grayscale Fashion-MNIST-like image or sketch one directly. Node B will apply local noise, rotation, and blur during preprocessing.',
            style: TextStyle(color: Color(0xFFCBD5E1), height: 1.4),
          ),
          const SizedBox(height: 16),
          Row(
            children: <Widget>[
              Expanded(
                child: _actionButton(
                  label: 'Upload Image',
                  icon: Icons.upload_file,
                  onPressed: _isRunning ? null : _pickImage,
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: _actionButton(
                  label: 'Clear Upload',
                  icon: Icons.clear,
                  onPressed: _isRunning ? null : _clearUploadedImage,
                  isSecondary: true,
                ),
              ),
            ],
          ),
          const SizedBox(height: 16),
          AspectRatio(
            aspectRatio: 1,
            child: Stack(
              children: <Widget>[
                Positioned.fill(
                  child: SketchPad(key: _sketchPadKey),
                ),
                Positioned(
                  right: 12,
                  top: 12,
                  child: _miniChip('Draw locally'),
                ),
              ],
            ),
          ),
          const SizedBox(height: 12),
          Row(
            children: <Widget>[
              Expanded(
                child: _actionButton(
                  label: 'Clear Canvas',
                  icon: Icons.layers_clear,
                  onPressed: _isRunning ? null : _clearCanvas,
                  isSecondary: true,
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: _actionButton(
                  label: 'Current Source',
                  icon: Icons.image_search,
                  onPressed: null,
                  isSecondary: true,
                ),
              ),
            ],
          ),
          if (_uploadedImageName != null) ...<Widget>[
            const SizedBox(height: 12),
            _sourcePreview(),
          ],
        ],
      ),
    );
  }

  Widget _sourcePreview() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: const Color(0xFF0F172A),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: const Color(0xFF334155)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const Text('Uploaded image', style: TextStyle(color: Colors.white, fontWeight: FontWeight.w700)),
          const SizedBox(height: 8),
          ClipRRect(
            borderRadius: BorderRadius.circular(12),
            child: Image.memory(
              _uploadedImageBytes!,
              height: 180,
              width: double.infinity,
              fit: BoxFit.cover,
            ),
          ),
          const SizedBox(height: 8),
          Text(_uploadedImageName ?? '', style: const TextStyle(color: Color(0xFFCBD5E1))),
        ],
      ),
    );
  }

  Widget _buildNodeControls() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(18),
      decoration: _panelDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const Text(
            'Two-Node Execution',
            style: TextStyle(color: Colors.white, fontSize: 20, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 8),
          const Text(
            'Node A runs on clean input. Node B reuses the same sample but applies lightweight augmentation locally before inference.',
            style: TextStyle(color: Color(0xFFCBD5E1), height: 1.4),
          ),
          const SizedBox(height: 16),
          Row(
            children: <Widget>[
              Expanded(
                child: _actionButton(
                  label: 'Run Node A',
                  icon: Icons.memory,
                  onPressed: _isRunning ? null : _runNodeA,
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: _actionButton(
                  label: 'Run Node B',
                  icon: Icons.blur_on,
                  onPressed: _isRunning ? null : _runNodeB,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildFusionControls() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(18),
      decoration: _panelDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const Text(
            'Lightweight Fusion',
            style: TextStyle(color: Colors.white, fontSize: 20, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 8),
          const Text(
            'Fuse both node outputs locally and compare the final prediction against the individual node predictions.',
            style: TextStyle(color: Color(0xFFCBD5E1), height: 1.4),
          ),
          const SizedBox(height: 14),
          DropdownButtonFormField<FusionStrategy>(
            initialValue: _selectedStrategy,
            dropdownColor: const Color(0xFF0F172A),
            decoration: _inputDecoration('Fusion Strategy'),
            style: const TextStyle(color: Colors.white),
            items: FusionStrategy.values
                .map(
                  (strategy) => DropdownMenuItem<FusionStrategy>(
                    value: strategy,
                    child: Text(_strategyLabel(strategy)),
                  ),
                )
                .toList(growable: false),
            onChanged: _isRunning
                ? null
                : (value) {
                    if (value == null) {
                      return;
                    }
                    setState(() {
                      _selectedStrategy = value;
                    });
                  },
          ),
          const SizedBox(height: 14),
          Row(
            children: <Widget>[
              const Expanded(
                child: Text(
                  'Node A Weight',
                  style: TextStyle(color: Colors.white, fontWeight: FontWeight.w600),
                ),
              ),
              Text(
                _weightA.toStringAsFixed(2),
                style: const TextStyle(color: Color(0xFF7DD3FC), fontWeight: FontWeight.w700),
              ),
            ],
          ),
          Slider(
            value: _weightA,
            min: 0.0,
            max: 1.0,
            divisions: 20,
            activeColor: const Color(0xFF38BDF8),
            inactiveColor: const Color(0xFF1E293B),
            onChanged: _isRunning
                ? null
                : (value) {
                    setState(() {
                      _weightA = value;
                    });
                  },
          ),
          Row(
            children: <Widget>[
              Expanded(
                child: _actionButton(
                  label: 'Fuse Results',
                  icon: Icons.merge_type,
                  onPressed: _isRunning ? null : _fuseResults,
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: _actionButton(
                  label: 'Benchmark Nodes',
                  icon: Icons.speed,
                  onPressed: _isRunning ? null : _runBenchmark,
                  isSecondary: true,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }

  Widget _buildResultsPanel() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(18),
      decoration: _panelDecoration(),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const Text(
            'Predictions and Comparison',
            style: TextStyle(color: Colors.white, fontSize: 20, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 14),
          _predictionCard(
            title: 'Prediction A',
            subtitle: 'Clean node inference',
            result: _nodeAResult,
            accent: const Color(0xFF38BDF8),
          ),
          const SizedBox(height: 12),
          _predictionCard(
            title: 'Prediction B',
            subtitle: 'Augmented node inference',
            result: _nodeBResult,
            accent: const Color(0xFFF59E0B),
          ),
          const SizedBox(height: 12),
          _fusedCard(),
          const SizedBox(height: 12),
          _comparisonCard(),
          const SizedBox(height: 12),
          _benchmarkCard(),
          const SizedBox(height: 12),
          _logsPanel(),
        ],
      ),
    );
  }

  Widget _benchmarkCard() {
    final results = _benchmarkResults;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF111827),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: const Color(0xFF334155)),
      ),
      child: results == null
          ? const Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text('On-device Benchmark', style: TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w700)),
                SizedBox(height: 8),
                Text('Run Benchmark Nodes to capture model size, RAM estimate, and latency stats.', style: TextStyle(color: Color(0xFF94A3B8))),
              ],
            )
          : Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                const Text('On-device Benchmark', style: TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w700)),
                const SizedBox(height: 10),
                ...results.map(
                  (result) => Padding(
                    padding: const EdgeInsets.only(bottom: 10),
                    child: Container(
                      width: double.infinity,
                      padding: const EdgeInsets.all(12),
                      decoration: BoxDecoration(
                        color: const Color(0xFF0F172A),
                        borderRadius: BorderRadius.circular(14),
                        border: Border.all(color: const Color(0xFF334155)),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: <Widget>[
                          Row(
                            children: <Widget>[
                              Expanded(
                                child: Text(
                                  result.nodeName,
                                  style: const TextStyle(color: Colors.white, fontSize: 15, fontWeight: FontWeight.w700),
                                ),
                              ),
                              if (result.usedFallback) _miniChip('Fallback'),
                            ],
                          ),
                          const SizedBox(height: 8),
                          Text(
                            'Size ${result.modelSizeLabel} | Tensor RAM est ${result.ramEstimateLabel}',
                            style: const TextStyle(color: Color(0xFFCBD5E1)),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            'Latency mean ${result.meanLatencyMs.toStringAsFixed(2)} ms | p50 ${result.p50LatencyMs.toStringAsFixed(2)} ms | '
                            'p90 ${result.p90LatencyMs.toStringAsFixed(2)} ms | max ${result.maxLatencyMs.toStringAsFixed(2)} ms',
                            style: const TextStyle(color: Color(0xFFCBD5E1)),
                          ),
                          const SizedBox(height: 4),
                          Text(
                            'Runs warmup=${result.warmupRuns}, timed=${result.timedRuns}',
                            style: const TextStyle(color: Color(0xFF94A3B8)),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ],
            ),
    );
  }

  Widget _predictionCard({
    required String title,
    required String subtitle,
    required PredictionResult? result,
    required Color accent,
  }) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF0F172A),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: accent.withAlpha(89)),
      ),
      child: result == null
          ? Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text(title, style: const TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w700)),
                const SizedBox(height: 4),
                Text(subtitle, style: const TextStyle(color: Color(0xFF94A3B8))),
                const SizedBox(height: 12),
                Text(
                  'No result yet.',
                  style: TextStyle(color: accent, fontWeight: FontWeight.w700),
                ),
              ],
            )
          : Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Row(
                  children: <Widget>[
                    Expanded(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: <Widget>[
                          Text(title, style: const TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w700)),
                          const SizedBox(height: 4),
                          Text(subtitle, style: const TextStyle(color: Color(0xFF94A3B8))),
                        ],
                      ),
                    ),
                    _miniChip(result.preprocessingMode),
                  ],
                ),
                const SizedBox(height: 12),
                Text(result.label, style: TextStyle(color: accent, fontSize: 22, fontWeight: FontWeight.w800)),
                const SizedBox(height: 4),
                Text(
                  'Confidence ${_percent(result.confidence)} • ${result.inferenceTimeMs} ms',
                  style: const TextStyle(color: Color(0xFFCBD5E1)),
                ),
                const SizedBox(height: 12),
                _probabilityBars(result.probabilities),
              ],
            ),
    );
  }

  Widget _fusedCard() {
    final result = _fusionResult;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF0B1324),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: const Color(0xFF22C55E).withAlpha(115)),
      ),
      child: result == null
          ? const Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Text('Fused Prediction', style: TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w700)),
                SizedBox(height: 4),
                Text('Fuse both node results to compute the lightweight consensus.', style: TextStyle(color: Color(0xFF94A3B8))),
                SizedBox(height: 12),
                Text('No fused result yet.', style: TextStyle(color: Color(0xFF22C55E), fontWeight: FontWeight.w700)),
              ],
            )
          : Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: <Widget>[
                Row(
                  children: <Widget>[
                    const Expanded(
                      child: Text('Fused Prediction', style: TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w700)),
                    ),
                    _miniChip(_strategyLabel(result.strategy)),
                  ],
                ),
                const SizedBox(height: 6),
                Text(result.label, style: const TextStyle(color: Color(0xFF22C55E), fontSize: 24, fontWeight: FontWeight.w900)),
                const SizedBox(height: 4),
                Text(
                  'Confidence ${_percent(result.confidence)} • ${result.fusionTimeMs} ms',
                  style: const TextStyle(color: Color(0xFFCBD5E1)),
                ),
                const SizedBox(height: 10),
                _probabilityBars(result.probabilities),
              ],
            ),
    );
  }

  Widget _comparisonCard() {
    final nodeA = _nodeAResult;
    final nodeB = _nodeBResult;
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF111827),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: const Color(0xFF334155)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const Text('Node Comparison', style: TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w700)),
          const SizedBox(height: 10),
          Row(
            children: <Widget>[
              Expanded(child: _comparisonTile('Node A', nodeA?.label ?? '-', nodeA == null ? '-' : _percent(nodeA.confidence), const Color(0xFF38BDF8))),
              const SizedBox(width: 12),
              Expanded(child: _comparisonTile('Node B', nodeB?.label ?? '-', nodeB == null ? '-' : _percent(nodeB.confidence), const Color(0xFFF59E0B))),
            ],
          ),
          const SizedBox(height: 10),
          Text(
            nodeA != null && nodeB != null
                ? (nodeA.label == nodeB.label ? 'Both nodes agree before fusion.' : 'Nodes disagree, which makes fusion meaningful for the case study.')
                : 'Run both nodes to compare outputs.',
            style: const TextStyle(color: Color(0xFFCBD5E1)),
          ),
        ],
      ),
    );
  }

  Widget _comparisonTile(String title, String label, String confidence, Color accent) {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: const Color(0xFF0F172A),
        borderRadius: BorderRadius.circular(14),
        border: Border.all(color: accent.withAlpha(89)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          Text(title, style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w700)),
          const SizedBox(height: 6),
          Text(label, style: TextStyle(color: accent, fontSize: 18, fontWeight: FontWeight.w800)),
          const SizedBox(height: 4),
          Text('Confidence $confidence', style: const TextStyle(color: Color(0xFFCBD5E1))),
        ],
      ),
    );
  }

  Widget _logsPanel() {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: const Color(0xFF0F172A),
        borderRadius: BorderRadius.circular(18),
        border: Border.all(color: const Color(0xFF334155)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: <Widget>[
          const Text('Logs', style: TextStyle(color: Colors.white, fontSize: 16, fontWeight: FontWeight.w700)),
          const SizedBox(height: 8),
          if (_logs.isEmpty)
            const Text('Node outputs and fusion details will appear here.', style: TextStyle(color: Color(0xFF94A3B8)))
          else
            Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: _logs
                  .take(6)
                  .map(
                    (entry) => Padding(
                      padding: const EdgeInsets.only(bottom: 6),
                      child: Text(entry, style: const TextStyle(color: Color(0xFFCBD5E1), height: 1.3)),
                    ),
                  )
                  .toList(growable: false),
            ),
        ],
      ),
    );
  }

  Widget _probabilityBars(List<double> probabilities) {
    final indexed = probabilities.asMap().entries.toList(growable: false)
      ..sort((a, b) => b.value.compareTo(a.value));
    final topThree = indexed.take(3).toList(growable: false);

    return Column(
      children: topThree
          .map(
            (entry) => Padding(
              padding: const EdgeInsets.only(bottom: 8),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: <Widget>[
                  Row(
                    children: <Widget>[
                      Expanded(
                        child: Text(
                          PreprocessingService.classLabels[entry.key],
                          style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w600),
                        ),
                      ),
                      Text(_percent(entry.value), style: const TextStyle(color: Color(0xFFCBD5E1))),
                    ],
                  ),
                  const SizedBox(height: 4),
                  ClipRRect(
                    borderRadius: BorderRadius.circular(999),
                    child: LinearProgressIndicator(
                      value: entry.value,
                      minHeight: 8,
                      backgroundColor: const Color(0xFF1E293B),
                      valueColor: AlwaysStoppedAnimation<Color>(entry.key == indexed.first.key ? const Color(0xFF22C55E) : const Color(0xFF38BDF8)),
                    ),
                  ),
                ],
              ),
            ),
          )
          .toList(growable: false),
    );
  }

  Widget _actionButton({
    required String label,
    required IconData icon,
    required VoidCallback? onPressed,
    bool isSecondary = false,
  }) {
    final backgroundColor = isSecondary ? const Color(0xFF0F172A) : const Color(0xFF2563EB);
    return ElevatedButton.icon(
      onPressed: onPressed,
      icon: Icon(icon, size: 18),
      label: Text(label),
      style: ElevatedButton.styleFrom(
        backgroundColor: backgroundColor,
        foregroundColor: Colors.white,
        disabledBackgroundColor: const Color(0xFF334155),
        disabledForegroundColor: const Color(0xFFCBD5E1),
        padding: const EdgeInsets.symmetric(vertical: 14, horizontal: 16),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      ),
    );
  }

  Widget _miniChip(String text) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      decoration: BoxDecoration(
        color: const Color(0xFF1E293B),
        borderRadius: BorderRadius.circular(999),
      ),
      child: Text(
        text,
        style: const TextStyle(color: Color(0xFFBAE6FD), fontSize: 12, fontWeight: FontWeight.w700),
      ),
    );
  }

  InputDecoration _inputDecoration(String label) {
    return InputDecoration(
      labelText: label,
      labelStyle: const TextStyle(color: Color(0xFFCBD5E1)),
      filled: true,
      fillColor: const Color(0xFF0F172A),
      border: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: Color(0xFF334155)),
      ),
      enabledBorder: OutlineInputBorder(
        borderRadius: BorderRadius.circular(14),
        borderSide: const BorderSide(color: Color(0xFF334155)),
      ),
    );
  }

  BoxDecoration _panelDecoration() {
    return BoxDecoration(
      color: const Color(0xFF0B1324),
      borderRadius: BorderRadius.circular(24),
      border: Border.all(color: const Color(0xFF1F2937)),
      boxShadow: const <BoxShadow>[
        BoxShadow(color: Color(0x33000000), blurRadius: 18, offset: Offset(0, 10)),
      ],
    );
  }
}
