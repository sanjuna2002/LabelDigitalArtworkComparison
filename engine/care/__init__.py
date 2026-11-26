"""Care symbol (icon) verification: work order icons vs label icons.

    names       the icon vocabulary (one name per distinct symbol)
    extract     work order icon grid + artwork icons (care fonts or drawings)
    preprocess  one icon image -> normalised model input (shared with training)
    classifier  ONNX model: icon image -> name + confidence
    compare     expected vs found, position by position -> MATCHED / WRONG / ...

Training code lives in care_v5/ (separate environment with PyTorch); the
app only needs onnxruntime and the exported model in care_v5/model/.
"""
