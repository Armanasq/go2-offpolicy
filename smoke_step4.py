"""Step 4 phase B smoke checks B-K1 and B-K3 (optimiser) and the dtype part of B-K2 (PREREG). B-K2's 400-iteration float32
run is `run_step4.sh k2`. usage: .venv-rl/bin/python smoke_step4.py"""
import jax, jax.numpy as jnp
import td3

F2 = td3.F1 | dict(num_updates=2)
ok = True


def one_step(opt, p):
    st = opt.init(p); upd, _ = opt.update(jax.tree_util.tree_map(jnp.zeros_like, p), st, p)
    return jax.tree_util.tree_map(lambda a, b: a + b, p, upd)


p = {'w': jnp.array([1.0, -2.0, 0.5], jnp.float32)}
L0 = td3.Learner(F2, n_cobs=10); L1 = td3.Learner(F2 | dict(weight_decay_actor=0.0), n_cobs=10)
hand = p['w'] * (1 - 3e-4 * 0.1)
a1 = one_step(L1.opt_actor, p)['w']; q1 = one_step(L1.opt, p)['w']; a0 = one_step(L0.opt_actor, p)['w']
k1 = bool(jnp.all(a1 == p['w'])) and float(jnp.max(jnp.abs(q1 / hand - 1))) < 1e-7 and float(jnp.max(jnp.abs(a0 / hand - 1))) < 1e-7
print(f'B-K1 wd_actor=0 leaves actor unchanged: {bool(jnp.all(a1 == p["w"]))}; critic decays to hand value: '
      f'{float(jnp.max(jnp.abs(q1 / hand - 1))):.1e}; default actor decays to hand value: {float(jnp.max(jnp.abs(a0 / hand - 1))):.1e} '
      f'{"PASS" if k1 else "FAIL"}'); ok &= k1
k3 = L0.opt_actor is L0.opt
print(f'B-K3 weight_decay_actor unset -> actor uses the shared optimiser object: {"PASS" if k3 else "FAIL"}'); ok &= k3


def dtypes(L):
    pa = L.actor.init(jax.random.PRNGKey(0), jnp.zeros((1, 48)))
    pq = L.q.init(jax.random.PRNGKey(0), jnp.zeros((1, 10)), jnp.zeros((1, 12)))
    ja = jax.make_jaxpr(lambda x: L.actor.apply(pa, x))(jnp.zeros((1, 48)))
    jq = jax.make_jaxpr(lambda o, a: L.q.apply(pq, o, a))(jnp.zeros((1, 10)), jnp.zeros((1, 12)))
    dots = [e for j in (ja, jq) for e in j.jaxpr.eqns if e.primitive.name == 'dot_general']
    return sorted({str(e.outvars[0].aval.dtype) for e in dots}), len(dots)


d32, n32 = dtypes(td3.Learner(F2 | dict(bf16=False), n_cobs=10)); d16, n16 = dtypes(L0)
k2 = d32 == ['float32'] and d16 == ['bfloat16'] and n32 == n16 == 8
print(f'B-K2 (dtype) bf16 off: {n32} matmuls in {d32}; default: {n16} in {d16} {"PASS" if k2 else "FAIL"}'); ok &= k2
print('SMOKE (B-K1, B-K2 dtype, B-K3)', 'PASS' if ok else 'FAIL')
