"""F1_s0 ran out of GPU memory (a 960 MiB allocation inside jit_chunk = one 1024 x 5120 x 48 float32 buffer array). Test:
does XLA's compiled chunk need temporary memory that grows with the replay buffer (a copy of the buffer instead of an
in-place update of the donated carry)? Compile chunk for two buffer lengths and compare memory_analysis()."""
import json, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import jax, jax.numpy as jnp
import td3
out = {}
env = td3.make_env(1024)
for L in (256, 1024):
    cfg = td3.F1 | dict(buffer_per_env=L)
    lr, chunk = td3.make_trainer(cfg, env)
    st = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), 1024))
    p = lr.init(jax.random.PRNGKey(1)); buf = td3.buffer_init(1024, L, 48, lr.n_cobs, 12)
    nst = dict(o=td3.norm_init(48), co=td3.norm_init(lr.n_cobs))
    carry = (st, buf, jnp.zeros((), jnp.int32), p, nst, jnp.ones((1024, 1)), jax.random.PRNGKey(2))
    ma = chunk.lower(carry, 8).compile().memory_analysis()
    out[L] = dict(buffer_GB=td3.buffer_bytes(buf) / 1e9, temp_GB=ma.temp_size_in_bytes / 1e9, arg_GB=ma.argument_size_in_bytes / 1e9,
                  alias_GB=ma.alias_size_in_bytes / 1e9, out_GB=ma.output_size_in_bytes / 1e9)
    print(L, out[L], flush=True)
d_buf = out[1024]['buffer_GB'] - out[256]['buffer_GB']; d_tmp = out[1024]['temp_GB'] - out[256]['temp_GB']
print(f'buffer grows {d_buf:.3f} GB, temp grows {d_tmp:.3f} GB -> temp/buffer slope {d_tmp / d_buf:.2f}')
(pathlib.Path(__file__).parent / 'diag_oom.json').write_text(json.dumps(out, indent=1))
