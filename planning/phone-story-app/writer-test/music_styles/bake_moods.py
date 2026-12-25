# Bakes music/band.bin for the phone: 7 styles x 4 moods, and how each note changes a style.
# The model's input layer adds up one row per token and then evens the result out (a layer norm), so the phone can redo it with this table.
# Layout, little-endian: Float32 even-out scale[256], bias[256], moods[7][4][256]; then Float16 notes[128][off, held, struck][256].
import json, numpy as np, mlx.core as mx, bake as b
ec = b.ec; M = json.load(open(b.here / "moods.json")); STRENGTH, NOTES = 3.0, 4.0
layers = b.depth.encoder.body.layers; norm = layers[-1]
c = {"temperature": mx.array([1.3], dtype=mx.float32), "top_k": mx.array([40], dtype=mx.int32)}
def run(tokens, whole=False):
    n = len(tokens); x = b.sl.Sequence(mx.array(np.array(tokens, np.int32).reshape(1, n, -1) + 7, dtype=mx.int32), mx.ones((1, n), dtype=mx.bool_))
    body = b.depth.encoder.body
    if whole: x, _ = body.step(x, b.depth.get_initial_state(1, x.channel_spec, constants=c, training=False)[0], training=False, constants=c)
    else:
        for l in layers[:-1]: x = l.layer(x, training=False, constants=c)
    return ec._array_to_numpy(x.values).astype(np.float64).reshape(n, 256)
def row(st, notes, drums): return st + list(notes) + ec._drum_tokens(drums) + ec._cfg_tokens(STRENGTH, NOTES, 1.0)
words = [(m[k], m["drums"]) for m in M.values() for k in ("theme", "calm", "tense", "close")]
st = [b.coca.tokenize(np.asarray(b.coca.embed(w, use_mapper=True), np.float32)).tolist() for w, _ in words]
moods = run([row(s, [-1] * 128, d) for s, (_, d) in zip(st, words)])
base = moods[0]; table = np.zeros((128, 3, 256))
for k in range(3):
    rows = []
    for p in range(128): n = [-1] * 128; n[p] = k; rows.append(row(st[0], n, words[0][1]))
    table[:, k] = run(rows) - base
g, off = [np.array(ec._array_to_numpy(v)).astype(np.float64).reshape(256) for v in (norm.scale, norm.bias)]
def even(x): x = x - x.mean(-1, keepdims=True); return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * g + off
rng = np.random.default_rng(3); worst = 0; got = []; want = []
for i in range(40):
    n = rng.choice([-1, 0, 1, 2], 128, p=[.5, .4, .05, .05]); j = i % len(st)
    got.append(even(moods[j] + sum(table[p, v].astype(np.float16) for p, v in enumerate(n) if v >= 0))); want.append(row(st[j], n, words[j][1]))
want = run(want, whole=True); print("CHECK biggest difference", abs(np.array(got) - want).max(), "typical size", abs(want).mean())
out = b.here / "band.bin"; out.write_bytes(np.concatenate([g, off, moods.reshape(-1)]).astype("<f4").tobytes() + table.astype("<f2").tobytes()); print(out.stat().st_size)
