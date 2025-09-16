import onnxruntime as ort
import numpy as np

print(ort.get_available_providers())

onnx_model_path = "out.onnx"

sess = ort.InferenceSession(onnx_model_path, providers=["CUDAExecutionProvider"])
print("Session created successfully!")


# ==== PARAMS ====

input_shape = (1, 3, 4, 7)
host_input = np.random.rand(*input_shape).astype(np.float32)
input_name = "global_input_0"
output_name = "global_output_0"  # oder "logits", je nach Modell


# ohne streamline: input_name = "x.17", output_name = "5"
input_name = "x.17"
output_name = "5"



detections = sess.run([output_name], {input_name: host_input})[0]

print("Detections:", detections)
print("Output shape:", detections.shape)