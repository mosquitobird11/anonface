# Third-party notices

The files in `models/` are converted (ONNX, fp16 weights, padded conv inputs, large models split into parts)
from the following projects (model A = RestoreFormer++, model B = GFPGAN):

| Model | Project | License |
|---|---|---|
| `restoreformer_pp_w16.onnx.part*` | RestoreFormer++ — https://github.com/wzhouxiff/RestoreFormerPlusPlus | Apache-2.0 |
| `gfpgan_1.4_w16.onnx.part*` | GFPGAN v1.4 — https://github.com/TencentARC/GFPGAN (ONNX export from https://huggingface.co/facefusion/models-3.0.0) | Apache-2.0 |
| `modnet_w16.onnx` | MODNet — https://github.com/ZHKKKe/MODNet | Apache-2.0 |
| `zipdepth_w16.onnx` | ZipDepth — https://github.com/fabiotosi92/ZipDepth | MIT |
| `yunet.onnx` | YuNet, OpenCV Zoo — https://github.com/opencv/opencv_zoo | Apache-2.0 |

ONNX Runtime Web (MIT, © Microsoft Corporation) is loaded from the jsDelivr CDN.

Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0

## ZipDepth — MIT License

Copyright (c) 2026 Fabio Tosi

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of
the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
