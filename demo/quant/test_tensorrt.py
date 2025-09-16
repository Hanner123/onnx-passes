import torch
import tensorrt as trt
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import onnx

# ==== PARAMS ====
onnx_model_path = "out.onnx"
input_shape = (1, 3, 4, 7)  # anpassen an dein Modell
input_name = "global_input_0"
output_name = "global_output_0"  # oder "logits", je nach Modell

input_name = "x.17"
output_name = "5"

# ==== LOAD ENGINE ====
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
parser = trt.OnnxParser(network, TRT_LOGGER)

with open(onnx_model_path, 'rb') as f:
    if not parser.parse(f.read()):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise RuntimeError("Fehler beim Parsen des ONNX-Modells")

config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 20)

# Optional: du kannst ein Dummy-Kalibrierungsprofil oder `IInt8EntropyCalibrator2` hier anhängen, wenn nötig

profile = builder.create_optimization_profile()
profile.set_shape(input_name, input_shape, input_shape, input_shape)
config.add_optimization_profile(profile)

#engine = builder.build_engine(network, config)
serialized_engine = builder.build_serialized_network(network, config)
runtime = trt.Runtime(TRT_LOGGER)
engine = runtime.deserialize_cuda_engine(serialized_engine)

context = engine.create_execution_context()

# ==== ALLOCATE BUFFERS ====
input_shape = (1, 3, 4, 7)
host_input = np.random.rand(*input_shape).astype(np.float32)
device_input = cuda.mem_alloc(host_input.nbytes)
context.set_tensor_address(input_name, int(device_input))


output_shape = (1, 3, 4, 7)
host_output = np.empty(output_shape, dtype=np.float32)
device_output = cuda.mem_alloc(host_output.nbytes)
context.set_tensor_address(output_name, int(device_output))


cuda.memcpy_htod(device_input, host_input)

# ==== SETUP CONTEXT ====
context.set_input_shape(input_name, input_shape)
bindings = [int(device_input), int(device_output)]

# ==== EXECUTE ====
torch_stream = torch.cuda.Stream()
stream_ptr = torch_stream.cuda_stream
with torch.cuda.stream(torch_stream): # nicht für mehr als 64 Bildern möglich
    context.execute_async_v3(stream_ptr)
torch_stream.synchronize()

print("Vorhersage:", host_output)
