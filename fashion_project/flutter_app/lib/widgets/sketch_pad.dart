import 'dart:math';

import 'package:flutter/material.dart';

class SketchPad extends StatefulWidget {
  const SketchPad({super.key, this.onChanged});

  final VoidCallback? onChanged;

  @override
  SketchPadState createState() => SketchPadState();
}

class SketchPadState extends State<SketchPad> {
  static const int gridSize = 28;

  final List<List<Offset>> _strokes = <List<Offset>>[];
  List<Offset> _currentStroke = <Offset>[];
  Size _canvasSize = const Size(280, 280);

  bool get hasInk => _strokes.isNotEmpty || _currentStroke.isNotEmpty;

  void clear() {
    setState(() {
      _strokes.clear();
      _currentStroke = <Offset>[];
    });
    widget.onChanged?.call();
  }

  List<List<double>> exportMatrix() {
    final matrix = List<List<double>>.generate(
      gridSize,
      (_) => List<double>.filled(gridSize, 0.0, growable: false),
      growable: false,
    );

    for (final stroke in <List<Offset>>[..._strokes, if (_currentStroke.isNotEmpty) _currentStroke]) {
      if (stroke.isEmpty) {
        continue;
      }
      if (stroke.length == 1) {
        _paintPoint(matrix, stroke.first);
        continue;
      }

      for (var index = 0; index < stroke.length - 1; index++) {
        _paintLine(matrix, stroke[index], stroke[index + 1]);
      }
    }

    return matrix;
  }

  void _startStroke(Offset position) {
    setState(() {
      _currentStroke = <Offset>[position];
    });
    widget.onChanged?.call();
  }

  void _updateStroke(Offset position) {
    setState(() {
      _currentStroke.add(position);
    });
    widget.onChanged?.call();
  }

  void _endStroke() {
    setState(() {
      if (_currentStroke.isNotEmpty) {
        _strokes.add(List<Offset>.from(_currentStroke));
        _currentStroke = <Offset>[];
      }
    });
    widget.onChanged?.call();
  }

  void _paintLine(List<List<double>> matrix, Offset start, Offset end) {
    final distance = (end - start).distance;
    final steps = max(1, (distance / 1.5).ceil());

    for (var step = 0; step <= steps; step++) {
      final t = step / steps;
      final point = Offset.lerp(start, end, t) ?? start;
      _paintPoint(matrix, point);
    }
  }

  void _paintPoint(List<List<double>> matrix, Offset point) {
    final cellX = ((point.dx / _canvasSize.width) * (gridSize - 1)).round();
    final cellY = ((point.dy / _canvasSize.height) * (gridSize - 1)).round();

    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        final x = cellX + dx;
        final y = cellY + dy;
        if (x < 0 || x >= gridSize || y < 0 || y >= gridSize) {
          continue;
        }
        matrix[y][x] = max(matrix[y][x], 1.0);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, constraints) {
        _canvasSize = Size(constraints.maxWidth, constraints.maxWidth);

        return GestureDetector(
          onPanStart: (details) {
            final local = _clampOffset(details.localPosition);
            _startStroke(local);
          },
          onPanUpdate: (details) {
            final local = _clampOffset(details.localPosition);
            _updateStroke(local);
          },
          onPanEnd: (_) => _endStroke(),
          onPanCancel: _endStroke,
          child: Container(
            height: constraints.maxWidth,
            decoration: BoxDecoration(
              color: const Color(0xFF111827),
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: const Color(0xFF374151)),
            ),
            child: CustomPaint(
              painter: _SketchPainter(
                strokes: _strokes,
                currentStroke: _currentStroke,
              ),
              child: const SizedBox.expand(),
            ),
          ),
        );
      },
    );
  }

  Offset _clampOffset(Offset offset) {
    return Offset(
      offset.dx.clamp(0.0, _canvasSize.width),
      offset.dy.clamp(0.0, _canvasSize.height),
    );
  }
}

class _SketchPainter extends CustomPainter {
  _SketchPainter({
    required this.strokes,
    required this.currentStroke,
  });

  final List<List<Offset>> strokes;
  final List<Offset> currentStroke;

  @override
  void paint(Canvas canvas, Size size) {
    final background = Paint()..color = const Color(0xFF111827);
    canvas.drawRect(Offset.zero & size, background);

    final gridPaint = Paint()
      ..color = const Color(0xFF1F2937)
      ..style = PaintingStyle.stroke
      ..strokeWidth = 0.6;

    const gridDivisions = 4;
    for (var index = 1; index < gridDivisions; index++) {
      final x = size.width * index / gridDivisions;
      final y = size.height * index / gridDivisions;
      canvas.drawLine(Offset(x, 0), Offset(x, size.height), gridPaint);
      canvas.drawLine(Offset(0, y), Offset(size.width, y), gridPaint);
    }

    final strokePaint = Paint()
      ..color = Colors.white
      ..strokeCap = StrokeCap.round
      ..strokeWidth = 14
      ..style = PaintingStyle.stroke;

    void drawStroke(List<Offset> stroke) {
      if (stroke.isEmpty) {
        return;
      }
      if (stroke.length == 1) {
        canvas.drawCircle(stroke.first, 7, Paint()..color = Colors.white);
        return;
      }
      final path = Path()..moveTo(stroke.first.dx, stroke.first.dy);
      for (var index = 1; index < stroke.length; index++) {
        path.lineTo(stroke[index].dx, stroke[index].dy);
      }
      canvas.drawPath(path, strokePaint);
    }

    for (final stroke in strokes) {
      drawStroke(stroke);
    }
    drawStroke(currentStroke);
  }

  @override
  bool shouldRepaint(covariant _SketchPainter oldDelegate) {
    return oldDelegate.strokes != strokes || oldDelegate.currentStroke != currentStroke;
  }
}
