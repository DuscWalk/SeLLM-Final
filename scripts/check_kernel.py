"""python -m scripts.check_kernel; TRITON_INTERPRET=1 python -m scripts.check_kernel"""

import os

import torch
import triton

from gdnlab.decode import _decode, decode
from gdnlab.ops import step


def compile_only():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    for arch in (80, 90):
        for dk, dv in ((31, 13), (64, 64), (128, 128)):
            for delta in (False, True):
                constants = dict(
                    DK=dk, DV=dv, TK=triton.next_power_of_2(dk), TV=8, DELTA=delta
                )
                pointers = dict(
                    Q="*bf16",
                    K="*bf16",
                    V="*bf16",
                    G="*fp32",
                    B="*fp32",
                    S="*fp32",
                    Y="*bf16",
                    Next="*fp32",
                )
                src = ASTSource(
                    _decode,
                    signature={**pointers, **dict.fromkeys(constants, "constexpr")},
                    constexprs=constants,
                )
                binary = triton.compile(
                    src, target=GPUTarget("cuda", arch, 32), options={"num_warps": 2}
                )
                assert binary.asm["cubin"]
                print(f"sm{arch} {dk=} {dv=} {delta=} bytes={len(binary.asm['cubin'])}")


def interpret():
    torch.manual_seed(5)
    for dk, dv in ((1, 1), (31, 13), (64, 64), (128, 128)):
        for delta in (False, True):
            q, k, v = (torch.randn(1, 2, n) for n in (dk, dk, dv))
            k = torch.nn.functional.normalize(k, dim=-1)
            g = -torch.rand(1, 2)
            b = torch.rand(1, 2)
            s = torch.randn(1, 2, dk, dv).mT
            args = (q, k, v, g, b, s)
            expected = step(*args, delta=delta)
            actual = decode(*args, delta=delta)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
            print(f"interpreter {dk=} {dv=} {delta=} OK")


if __name__ == "__main__":
    if os.getenv("TRITON_INTERPRET") == "1":
        interpret()
    else:
        compile_only()
