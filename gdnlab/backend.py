"""Adapter for the optional FLA training kernels. Reference math lives in ops.py."""


def fast(q, k, v, g, beta, state=None, *, delta=True, return_state=True):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.simple_gla import chunk_simple_gla

    # Use the default K-by-V layout inside FLA. The public API is V-by-K.
    kwargs = dict(
        q=q,
        k=k,
        g=g,
        scale=1.0,
        initial_state=None if state is None else state.mT.contiguous(),
        output_final_state=return_state,
    )
    if delta:
        y, s = chunk_gated_delta_rule(v=v, beta=beta, **kwargs)
    else:
        y, s = chunk_simple_gla(v=(v * beta.unsqueeze(-1)).to(v.dtype), **kwargs)
    return y, None if s is None else s.mT.contiguous()
