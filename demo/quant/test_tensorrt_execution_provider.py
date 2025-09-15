import onnxruntime as ort

print(ort.get_available_providers())

sess = ort.InferenceSession("out.onnx", providers=["TensorrtExecutionProvider"])
print("Session created successfully!")