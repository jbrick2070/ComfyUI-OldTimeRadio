# Makes the phone's voice model: full-quality Kokoro stored in half the space (163 MB instead of 325).
# Usage: make_half.py <full model.onnx from onnx-community/Kokoro-82M-v1.0-ONNX> <sherpa-onnx model.int8.onnx> <out.onnx>
# Big weights are saved as 16-bit with a step that widens them again as the app loads, so the voices are worked out at full precision.
# The names and notes sherpa-onnx expects are copied from its own (int8) model.
import sys
import numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto
full, small, out = onnx.load(sys.argv[1]), onnx.load(sys.argv[2], load_external_data=False), sys.argv[3]
g = full.graph; casts = []
for w in g.initializer:
    if w.data_type != TensorProto.FLOAT: continue
    a = numpy_helper.to_array(w)
    if a.size < 256 or np.abs(a).max() > 60000: continue
    name = w.name; w.CopyFrom(numpy_helper.from_array(a.astype(np.float16), name + "_half"))
    casts.append(helper.make_node("Cast", [name + "_half"], [name], name=name + "_widen", to=TensorProto.FLOAT))
nodes = list(g.node); del g.node[:]; g.node.extend(casts + nodes)
swap = {g.input[0].name: "tokens", g.output[0].name: "audio"}
for n in g.node:
    for names in (n.input, n.output):
        for i, v in enumerate(names):
            if v in swap: names[i] = swap[v]
g.input[0].name, g.output[0].name = "tokens", "audio"
del full.metadata_props[:]
for p in small.metadata_props:
    if p.key != "onnx.infer": full.metadata_props.add(key=p.key, value=p.value)
onnx.checker.check_model(full); onnx.save(full, out); print(len(casts), "weights halved")
