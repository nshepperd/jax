import os
# os.environ['XLA_FLAGS'] = "--xla_gpu_dump_autotune_tolerance_matrix=true"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'
os.environ['TF_CPP_VMODULE'] = 'autotuner=3,autotuner_pass=3'


import jax
import jax.numpy as jnp

# @jax.jit
# def fwd(q,k,v):
#   o = jax.nn.dot_product_attention(q,k,v)
#   return o

# q = jax.random.normal(jax.random.PRNGKey(0), [1,97,1,59], dtype=jnp.float16)
# k = jax.random.normal(jax.random.PRNGKey(1), [1,97,1,59], dtype=jnp.float16)
# v = jax.random.normal(jax.random.PRNGKey(2), [1,97,1,59], dtype=jnp.float16)
# o = fwd(q,k,v)
# o.block_until_ready()

x = jax.random.normal(jax.random.key(0), [1,1024,104,104], dtype=jnp.bfloat16)
w = jax.random.normal(jax.random.key(1), [1024,1024,3,3], dtype=jnp.bfloat16)
w = w.at[0,0,0,0].set(100.0)
@jax.jit
def fwd(x, w):
  return jax.lax.conv_general_dilated(x, w, window_strides=(1,1), padding='SAME', dimension_numbers=('NCHW','OIHW','NCHW'))
fwd(x,w).block_until_ready()
# LD_LIBRARY_PATH="/usr/local/cuda/compat" XLA_PYTHON_CLIENT_ALLOCATOR="cuda_async"
with open('autotune_results.txt', 'w') as f:
    f.write(jax.serialize_autotune_results(as_textproto=True).decode('utf-8'))

print('=== CLEARING AUTOTUNING CACHE ===')
jax.clear_autotune_results()
jax.clear_caches()
print('=== CACHE CLEARED ===')
fwd.lower(x,w).compile()
print(jax.serialize_autotune_results(as_textproto=True).decode('utf-8'))