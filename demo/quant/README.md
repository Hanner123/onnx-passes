# Demonstration of Importing and Inlining Brevitas Quantizers
This demo model comprises a simple uniform per-tensor quantizer exported from
[Brevitas](https://github.com/Xilinx/brevitas). These quantizers implement a similar quantization schemed as
the standard ONNX Quantize-Dequantize format, but as single, unified operator
instead of two separate, one for each half. Anyway, the underlying operations of
quantizing and dequantizing the input tensor can be inlined into the graph as a
chain of scaling and rounding operations.
```bash
netron --browse model.onnx
```

## Importing into the Custom Opset Domain
To make the model executable via ONNX Runtime, the custom Quant operator needs
to be imported into the custom opset domain `onnx_passes.ops` which is the one
registered with reference implementations of the QONNX Quant operator in pure
ONNX via ONNX Script. This step is necessary and must be done first, to enable
verification of the model after applying passes.
```bash
onnx-passes -c cfg.yaml -o out.onnx model.onnx import-qonnx checker verify
netron --browse out.onnx
```

## Inlining and Streamlining Quantizers into the Graph
Once the Quant operators are imported for model verification, they can be
inlined and streamlined which results in a model equivalently implementing the
quantization operation as a chain of scaling, clipping, rounding and scaling
operations from the standard ONNX opset.
```bash
onnx-passes -c cfg.yaml -o out.onnx model.onnx import-qonnx inline-qonnx streamline checker verify
netron --browse out.onnx
```

# tensorrt so wie sonst bei qonnx brevitas export verwenden: 
python test_tensorrt.py
funktioniert mit 
onnx-passes -c cfg.yaml -o out.onnx model.onnx import-qonnx
onnx-passes -c cfg.yaml -o out.onnx model.onnx import-qonnx inline-qonnx streamline

ohne streamline: funktioniert auch, nur input/output name muss geändert werden



# tensorrt als execution provider bei qonnx brevitas export verwenden: funktioniert nach streamline:

onnx-passes -c cfg.yaml -o out.onnx model.onnx import-qonnx
onnx-passes -c cfg.yaml -o out.onnx model.onnx import-qonnx inline-qonnx streamline

Applied 1 of general pattern rewrite rules.
Applied 1 of general pattern rewrite rules.
Applied 5 of general pattern rewrite rules.
Applied 1 of general pattern rewrite rules.
Applied 7 of general pattern rewrite rules.
Applied 1 of general pattern rewrite rules.
Applied 2 of general pattern rewrite rules.
Applied 1 of general pattern rewrite rules.
Applied 3 of general pattern rewrite rules.
Applied 3 of general pattern rewrite rules.
Applied 1 of general pattern rewrite rules.
Applied 1 of general pattern rewrite rules.
Applied 1 of general pattern rewrite rules.

(.venv) hanna@ceg-420:~/git/onnx-passes/demo/quant$ python test_tensorrt_execution_provider.py
['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
Session created successfully!

ohne streamline: gibt fehler aus, trifft keine Vorhersage - ONNX-Modell nicht mit dem TensorRT Execution Provider kompatibel

cfg eintragen


# CUDAExecutionProvider funktioniert
mit und ohne Streamline ohne Fehler



# Vergleiche Tensorrt mit Tensorrt als Execution Prtovider - Mit Throughput etc??
c


# alle pfade setzen:
export LD_LIBRARY_PATH=$HOME/.local/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:\
$HOME/.local/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:\
$HOME/.local/lib/python3.10/site-packages/nvidia/cublas/lib:\
$HOME/.local/lib/python3.10/site-packages/nvidia/cudnn/lib:\
$HOME/.local/lib/python3.10/site-packages/nvidia/cufft/lib:\
$HOME/.local/lib/python3.10/site-packages/tensorrt_libs:\
$LD_LIBRARY_PATH

