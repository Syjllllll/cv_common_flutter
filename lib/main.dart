import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_object_detection/google_mlkit_object_detection.dart';
import 'package:permission_handler/permission_handler.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final cameras = await availableCameras();
  runApp(MyApp(cameras: cameras));
}

class MyApp extends StatelessWidget {
  const MyApp({required this.cameras, super.key});

  final List<CameraDescription> cameras;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Real-time Object Detection',
      theme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: Colors.blue)),
      home: DetectPage(cameras: cameras),
    );
  }
}

class DetectPage extends StatefulWidget {
  const DetectPage({required this.cameras, super.key});

  final List<CameraDescription> cameras;

  @override
  State<DetectPage> createState() => _DetectPageState();
}

class _DetectPageState extends State<DetectPage> {
  CameraController? _cameraController;
  ObjectDetector? _objectDetector;
  List<DetectedObject> _objects = const [];
  Size _imageSize = Size.zero;
  bool _isInitialized = false;
  bool _isProcessing = false;
  String? _error;
  DateTime _lastInferenceAt = DateTime.fromMillisecondsSinceEpoch(0);
  DateTime _fpsWindowStart = DateTime.now();
  int _framesInWindow = 0;
  double _inferenceFps = 0;

  @override
  void initState() {
    super.initState();
    _initialize();
  }

  Future<void> _initialize() async {
    final status = await Permission.camera.request();
    if (!status.isGranted) {
      setState(() {
        _error = '相机权限被拒绝，请在系统设置中开启后重试。';
      });
      return;
    }

    if (widget.cameras.isEmpty) {
      setState(() {
        _error = '未检测到可用摄像头。';
      });
      return;
    }

    final camera = widget.cameras.firstWhere(
      (item) => item.lensDirection == CameraLensDirection.back,
      orElse: () => widget.cameras.first,
    );

    final controller = CameraController(
      camera,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );

    try {
      await controller.initialize();

      final options = ObjectDetectorOptions(
        mode: DetectionMode.stream,
        classifyObjects: true,
        multipleObjects: true,
      );

      final detector = ObjectDetector(options: options);

      await controller.startImageStream(_processCameraImage);

      if (!mounted) {
        await controller.dispose();
        await detector.close();
        return;
      }

      setState(() {
        _cameraController = controller;
        _objectDetector = detector;
        _isInitialized = true;
      });
    } catch (e) {
      await controller.dispose();
      setState(() {
        _error = '相机初始化失败：$e';
      });
    }
  }

  Future<void> _processCameraImage(CameraImage image) async {
    if (_isProcessing || _objectDetector == null || !mounted) {
      return;
    }

    final now = DateTime.now();
    if (now.difference(_lastInferenceAt).inMilliseconds < 33) {
      return;
    }

    _isProcessing = true;
    _lastInferenceAt = now;

    try {
      final bytes = _concatenatePlanes(image.planes);
      final metadata = InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: _inputImageRotation(_cameraController!.description.sensorOrientation),
        format: InputImageFormat.yuv420,
        bytesPerRow: image.planes.first.bytesPerRow,
      );

      final inputImage = InputImage.fromBytes(bytes: bytes, metadata: metadata);
      final objects = await _objectDetector!.processImage(inputImage);

      if (!mounted) {
        return;
      }

      _framesInWindow += 1;
      final elapsed = now.difference(_fpsWindowStart).inMilliseconds;
      if (elapsed >= 1000) {
        _inferenceFps = _framesInWindow * 1000 / elapsed;
        _framesInWindow = 0;
        _fpsWindowStart = now;
      }

      setState(() {
        _objects = objects;
        _imageSize = metadata.size;
      });
    } catch (_) {
      if (mounted) {
        setState(() {
          _objects = const [];
        });
      }
    } finally {
      _isProcessing = false;
    }
  }

  InputImageRotation _inputImageRotation(int sensorOrientation) {
    return InputImageRotationValue.fromRawValue(sensorOrientation) ?? InputImageRotation.rotation0deg;
  }

  Uint8List _concatenatePlanes(List<Plane> planes) {
    final writeBuffer = BytesBuilder(copy: false);
    for (final plane in planes) {
      writeBuffer.add(plane.bytes);
    }
    return writeBuffer.toBytes();
  }

  @override
  void dispose() {
    _cameraController?.stopImageStream();
    _cameraController?.dispose();
    _objectDetector?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_error != null) {
      return Scaffold(
        appBar: AppBar(title: const Text('实时通用物体识别')),
        body: Center(child: Padding(padding: const EdgeInsets.all(16), child: Text(_error!))),
      );
    }

    if (!_isInitialized || _cameraController == null) {
      return Scaffold(
        appBar: AppBar(title: const Text('实时通用物体识别')),
        body: const Center(child: CircularProgressIndicator()),
      );
    }

    return Scaffold(
      appBar: AppBar(title: const Text('实时通用物体识别')),
      body: Center(
        child: AspectRatio(
          aspectRatio: _cameraController!.value.aspectRatio,
          child: Stack(
            fit: StackFit.expand,
            children: [
              CameraPreview(_cameraController!),
              CustomPaint(
                painter: DetectionPainter(
                  objects: _objects,
                  imageSize: _imageSize,
                ),
              ),
              Positioned(
                top: 12,
                left: 12,
                child: Container(
                  padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 8),
                  decoration: BoxDecoration(
                    color: Colors.black.withValues(alpha: 0.55),
                    borderRadius: BorderRadius.circular(10),
                  ),
                  child: Text(
                    'Objects: ${_objects.length}  FPS: ${_inferenceFps.toStringAsFixed(1)}',
                    style: const TextStyle(color: Colors.white, fontWeight: FontWeight.w600),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class DetectionPainter extends CustomPainter {
  DetectionPainter({required this.objects, required this.imageSize});

  final List<DetectedObject> objects;
  final Size imageSize;

  @override
  void paint(Canvas canvas, Size size) {
    if (imageSize == Size.zero) {
      return;
    }

    final boxPaint = Paint()
      ..color = Colors.lightGreenAccent
      ..strokeWidth = 2
      ..style = PaintingStyle.stroke;

    final textStyle = const TextStyle(
      color: Colors.white,
      fontSize: 12,
      fontWeight: FontWeight.w600,
    );

    final scaleX = size.width / imageSize.width;
    final scaleY = size.height / imageSize.height;

    for (final detectedObject in objects) {
      final rect = detectedObject.boundingBox;
      final mappedRect = Rect.fromLTRB(
        rect.left * scaleX,
        rect.top * scaleY,
        rect.right * scaleX,
        rect.bottom * scaleY,
      );

      canvas.drawRect(mappedRect, boxPaint);

      final topLabel = detectedObject.labels.isNotEmpty
          ? '${detectedObject.labels.first.text} ${(detectedObject.labels.first.confidence * 100).toStringAsFixed(1)}%'
          : 'Object';

      final painter = TextPainter(
        text: TextSpan(text: topLabel, style: textStyle),
        textDirection: TextDirection.ltr,
      )..layout(maxWidth: size.width);

      final background = Paint()..color = Colors.black.withValues(alpha: 0.55);
      final labelRect = Rect.fromLTWH(
        mappedRect.left,
        mappedRect.top - painter.height - 6,
        painter.width + 8,
        painter.height + 4,
      );
      canvas.drawRect(labelRect, background);
      painter.paint(canvas, Offset(mappedRect.left + 4, mappedRect.top - painter.height - 4));
    }
  }

  @override
  bool shouldRepaint(covariant DetectionPainter oldDelegate) {
    return oldDelegate.objects != objects || oldDelegate.imageSize != imageSize;
  }
}
