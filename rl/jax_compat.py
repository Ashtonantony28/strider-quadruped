"""Compatibility shim: Brax 0.14 still calls `jax.device_put_replicated`, which JAX >= 0.10 removed
(https://docs.jax.dev/en/latest/migrate_pmap.html). Re-provide it with the documented drop-in
(stack one copy per device, place with a pmap-compatible sharding). Import before brax.training."""
from __future__ import annotations

import jax
import jax.numpy as jnp


def _device_put_replicated(x, devices):
    n = len(devices)
    mesh = jax.sharding.Mesh(list(devices), ("d",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("d"))
    return jax.tree.map(lambda a: jax.device_put(jnp.stack([jnp.asarray(a)] * n), sharding), x)


def install() -> None:
    try:
        jax.device_put_replicated  # noqa: B018
    except AttributeError:
        jax.device_put_replicated = _device_put_replicated  # type: ignore[attr-defined]


install()
