import onnxruntime as ort
import numpy as np

print(ort.get_available_providers())

sess = ort.InferenceSession("out.onnx", providers=["TensorrtExecutionProvider"])
print("Session created successfully!")

input_shape = (1, 3, 4, 7)
host_input = np.random.rand(*input_shape).astype(np.float32)

inputs = {sess.get_inputs()[0].name: host_input}
outputs = sess.run(None, inputs)
print(outputs)