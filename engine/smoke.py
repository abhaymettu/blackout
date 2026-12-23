import ctypes as C
import torch, numpy as np
import task


def run():
    lib = C.CDLL("./libdevice.so")
    n, bits = 32, 12
    old, spec, _, _ = task.generate(666, n)
    old[0] = spec[0]
    dev = lambda arr: torch.from_numpy(arr).cuda()
    ts = [
        dev(spec),
        dev(old),
        dev(np.full(n, -1, np.int32)),
        torch.empty(n, 16, 16, dtype=torch.int32, device="cuda"),
        torch.empty(n, 4, dtype=torch.int32, device="cuda"),
    ]
    assert lib.verify(None, n, bits, 16, *[C.c_void_p(x.data_ptr()) for x in ts]) == 0
    res = ts[-1].cpu().numpy().view(np.uint32)
    for i in range(n):
        pairs = [
            (x, task.scalar(spec[i], x), task.scalar(old[i], x))
            for x in range(1 << bits)
        ]
        failures = [row for row in pairs if row[1] != row[2]]
        row = [
            len(pairs) - len(failures),
            *(failures[0] if failures else (0xFFFFFFFF, 0, 0)),
        ]
        assert res[i].tolist() == row, (i, res[i], row)
    print("VM agrees", n, bits, res[1])
    for t, cap in [(1, 89), (35, 75), (75, 75)]:
        q = torch.randn(3, t, 14, 64, device="cuda", dtype=torch.bfloat16)
        k, v = torch.randn(2, 3, 121, 2, 64, device="cuda", dtype=torch.bfloat16)[
            :, :, :cap
        ].unbind()
        a = torch.ops.aten._flash_attention_forward(
            q, k, v, None, None, t, cap, 0.0, True, False, num_splits=1
        )[0]
        mask = torch.ones(t, cap, device="cuda", dtype=torch.bool).tril(
            diagonal=cap - t
        )
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2).float(),
            k.transpose(1, 2).float(),
            v.transpose(1, 2).float(),
            mask,
            enable_gqa=True,
        ).transpose(1, 2)
        error = (a.float() - ref).abs().max().item()
        print("causal GQA", t, cap, error)
        assert error < 0.04
    path = task.download()
    tok = task.Tokens(path)
    prompt = tok.prompt(*task.generate(555, 32)[:3])
    print(
        path.name,
        len(tok.template),
        prompt.shape,
        tok.tok.decode(prompt[0].tolist(), skip_special_tokens=False),
    )


if __name__ == "__main__":
    run()
