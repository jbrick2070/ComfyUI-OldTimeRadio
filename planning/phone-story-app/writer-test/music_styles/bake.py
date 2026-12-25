# Bakes music styles for the phone: words in, 1 KB file out. Run once on a Mac; the app only carries the results.
# Needs beside it: google/ (mrt2_small.safetensors and the musiccoca text files, 1.7 GB, from google/magenta-realtime-2),
# exporters/ and examples/ (from mattmireles/magenta-realtime-2-iphone), and Python 3.12 with magenta-rt 3.0.0 and mlx 0.32.1.
import os, sys, json, pathlib
here = pathlib.Path(__file__).resolve().parent
from magenta_rt import paths as mp
mp.set_magenta_home(here / "google")
sys.path.insert(0, str(here / "exporters"))
import numpy as np, mlx.core as mx, sequence_layers.mlx as sl
from mrt2_coreml import paths as ep
ep.checkpoints_dir = lambda: here / "google" / "checkpoints"
import magenta_rt
if not hasattr(magenta_rt, 'MagentaRT2Mlxfn'): magenta_rt.MagentaRT2Mlxfn = None   # only the full Mac player needs it; baking a style does not
import magenta_rt.mlx.system as system
if not hasattr(system, 'MagentaRT2Sampler'): system.MagentaRT2Sampler = system.MagentaRTSampler   # renamed in version 3
import export_conditioning as ec
from magenta_rt.musiccoca import MusicCoCa
coca = MusicCoCa(here / "google/resources/musiccoca")
sampler = ec._build_mlx_sampler(); depth = sampler.layers[0]

def bake(words, drums=None, notes=None, strength=3.0):
    style = coca.tokenize(np.asarray(coca.embed(words, use_mapper=True), np.float32)).tolist()
    tokens = np.concatenate([np.array(x, np.int32) for x in (style, ec._note_tokens(notes or {}, 0, True), ec._drum_tokens(drums), ec._cfg_tokens(strength, 1.0, 1.0))]) + ec.IN_PROCESS_RESERVED_TOKEN_OFFSET
    block = sl.Sequence(mx.array(tokens.reshape(1, 1, -1), dtype=mx.int32), mx.ones((1, 1), dtype=mx.bool_))
    constants = {"temperature": mx.array([1.3], dtype=mx.float32), "top_k": mx.array([40], dtype=mx.int32)}
    state = depth.get_initial_state(1, block.channel_spec, constants=constants, training=False)
    out, _ = depth.encoder.body.step(block, state[0], training=False, constants=constants)
    return ec._array_to_numpy(out.values).astype("<f4").reshape(-1)

if __name__ == "__main__":
    out = here / "styles"; out.mkdir(exist_ok=True)
    mine = bake("smooth electronic"); ref = np.fromfile(here / "examples/test_vector_smooth_electronic.bin", "<f4")
    print("SHIPPED STYLE exact", mine.tobytes() == ref.tobytes(), "biggest difference", float(np.abs(mine - ref).max()))
    for name, (words, drums) in json.load(open(here / "styles.json")).items():
        v = bake(words, drums); v.tofile(out / f"{name}.bin"); print(name, v.shape, round(float(np.abs(v - ref).mean()), 3))
