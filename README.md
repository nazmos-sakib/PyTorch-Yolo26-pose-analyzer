# -PyTorch-Yolo26-pose-analyzer

Export YOLO Pose Model (Python)
```python
from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")
model.export(format="torchscript", opset=11, optimize=True)
```
Rename : _`.torchscript`_  ->  _`.pt`_ 

`LiteModuleLoader` is a special lightweight model loader for mobile.
It is smaller + faster than the normal Module.load()

Normal: loads full PyTorch runtime (heavier)
`Module.load(...)`

Lite:
LiteModuleLoader.load(...)

uses mobile interpreter. \
optimized for:
*     smaller APK
*     faster startup
*     lower memory




