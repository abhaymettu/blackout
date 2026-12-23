"""The resident graph and the two host-controlled comparisons."""

import ctypes as C
import time
import numpy as np
import torch
from model import Kernels, Policy, ptr
import task, lowering
from reference import host_step


class Engine:
    def __init__(self, folder, n, bits, oracle=None, page=None, kind=None):
        assert 1 <= bits <= 27 and 1 <= n <= 1024
        self.n = n
        self.bits = bits
        self.oracle = oracle
        self.tok = task.Tokens(folder)
        self.ops = Kernels()
        self.width = len(self.tok.template)
        self.kind = kind
        self.debug = kind is not None and kind >= 20
        self.prompt_len = (
            lowering.HEADER
            if kind is not None
            else self.tok.prompt(*task.generate(0, 1)[:3]).shape[1]
        )
        self.cue_width = 0 if kind is None else lowering.WIDTH
        self.cues = torch.empty(
            (n, 8, self.cue_width), device="cuda", dtype=torch.int32
        )
        self.stride = 23 + 8 * self.cue_width
        self.cap = (
            self.prompt_len + task.TURNS * self.stride + (task.TURNS - 1) * self.width
        )
        if self.debug:
            self.cap = max(self.prompt_len, self.width) + self.stride
        assert self.cap <= 672, (self.prompt_len, self.width, self.cap)
        self.policy = Policy(folder, self.tok, n, self.cap, self.ops)
        self.shards = min(256, 1 << max(0, bits - 8))
        self.partial = torch.empty(
            (n, self.shards, 16), device="cuda", dtype=torch.int32
        )
        gpu = lambda a: torch.as_tensor(a, device="cuda")
        self.vocab = gpu(self.tok.action)
        self.digits = gpu(self.tok.hex)
        self.pattern = gpu(self.tok.template)
        self.first = torch.full((n,), -1, device="cuda", dtype=torch.int32)
        self.spec = torch.empty((n, 16), device="cuda", dtype=torch.uint8)
        self.seed_ids = torch.empty(
            (n, self.prompt_len), device="cuda", dtype=torch.int32
        )
        self.draws = torch.empty((task.TURNS, n, 24), device="cuda")

        def alloc(*shape, dtype=torch.int32):
            return torch.zeros(task.TURNS, n, *shape, device="cuda", dtype=dtype)

        self.out = dict(
            ids=alloc(24),
            patch=alloc(16, dtype=torch.uint8),
            logits=alloc(24, 14, dtype=torch.float32),
            logp=alloc(24, dtype=torch.float32),
            result=alloc(4),
            reward=alloc(2, dtype=torch.float32),
            active=alloc(),
            obs=alloc(self.width),
        )
        if self.debug:
            self.table = gpu(lowering.table(self.tok, self.kind))
            self.visited = torch.empty_like(self.first)
            self.out.update(diagnosis=alloc(8, 7), next_cues=alloc(8, self.cue_width))
        self.page = page
        self.page_ptr = ptr()
        if page is not None:
            err = self.ops.lib.map_page(
                ptr(C.addressof(C.c_byte.from_buffer(page))), C.byref(self.page_ptr)
            )
            if err:
                raise RuntimeError(f"cudaHostRegister failed {err}")
        self.graphs = {}
        self.topologies = {}

    def load(self, seed, draw_seed=None):
        old, target, positions, draws = task.generate(
            seed, self.n, draw_seed, wide=self.debug
        )
        if self.oracle:
            old = self.oracle.validate(old)
            target = self.oracle.validate(target)
        if self.kind is None:
            ids = self.tok.prompt(old, target, positions)
        else:
            ids, cues = lowering.encode(self.tok, old, target, positions, self.kind)
            self.cues.copy_(torch.from_numpy(cues))
        self.inputs = dict(
            old=old, target=target, positions=positions, prompt=ids, draws=draws
        )
        if self.kind is not None:
            self.inputs["cues"] = cues
        for dst, x in [(self.spec, target), (self.seed_ids, ids), (self.draws, draws)]:
            dst.copy_(torch.from_numpy(x))
        self.first.fill_(-1)
        if self.debug:
            self.visited.zero_()
        for x in self.out.values():
            x.zero_()

    def mark(self, step):
        if self.page is not None:
            self.ops.call(
                "stamp",
                self.page_ptr,
                step,
                self.n,
                self.first,
                self.out["active"][max(0, step - 1)],
            )

    def generate(self, r):
        o = self.out
        start = (
            0
            if r == 0
            else self.prompt_len + self.stride + (r - 1) * (self.stride + self.width)
        )
        # Debug turns have bounded context. The failure record and the
        # accumulated unit test annotations are the full recurrent state.
        if self.debug:
            start = 0
        cues = o["next_cues"][r - 1] if r and self.debug else self.cues
        tokens = self.seed_ids if r == 0 else o["obs"][r - 1]
        for j in range(24):
            if self.cue_width and j % 3 == 0:
                tokens = torch.cat((tokens, cues[:, j // 3]), 1)
            logits = self.policy.forward(tokens, start)
            self.ops.call(
                "sample",
                self.n,
                j,
                task.TEMP,
                logits,
                self.vocab,
                self.first,
                self.draws[r],
                o["ids"][r],
                o["logits"][r],
                o["logp"][r],
                o["patch"][r],
            )
            start += tokens.shape[1]
            tokens = o["ids"][r, :, j : j + 1]

    def env(self, r):
        o = self.out
        self.ops.call(
            "verify",
            self.n,
            self.bits,
            self.shards,
            self.spec,
            o["patch"][r],
            self.first,
            self.partial,
            o["result"][r],
        )
        self.ops.call(
            "feedback",
            self.n,
            r,
            self.bits,
            self.width,
            o["result"][r],
            o["ids"][r],
            self.digits,
            self.pattern,
            self.first,
            o["obs"][r],
            o["reward"][r],
            o["active"][r],
        )
        if self.debug:
            self.ops.call(
                "diagnose",
                self.n,
                self.cue_width,
                self.spec,
                o["patch"][r],
                o["result"][r],
                self.first,
                o["next_cues"][r - 1] if r else self.cues,
                self.table,
                self.visited,
                o["diagnosis"][r],
                o["next_cues"][r],
            )
        self.mark(r + 1)

    def resident(self):
        self.mark(0)
        for r in range(task.TURNS):
            self.generate(r)
            self.env(r)

    def capture(self, comparison=True):
        # One pool can be reused for disjoint, fully consumed temporaries.
        # All cross-segment tensors were allocated prior to capture.
        self.load(0)
        self.resident()
        torch.cuda.synchronize()
        self.load(1)
        pool = torch.cuda.graph_pool_handle()

        def record(name, f):
            g = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(g, stream=torch.cuda.current_stream(), pool=pool):
                f()
            g.instantiate()
            self.topologies[name] = self.ops.topology(g)
            self.graphs[name] = g

        record("resident", self.resident)
        if comparison:
            for r in range(task.TURNS):
                record(f"policy{r}", lambda: self.generate(r))
                record(f"env{r}", lambda: self.env(r))
        torch.cuda.synchronize()
        self.load(0)
        self.graphs["resident"].replay()
        torch.cuda.synchronize()

    def finish(self):
        arrays = {k: v.cpu().numpy() for k, v in self.out.items()}
        arrays["first"] = self.first.cpu().numpy()
        arrays.update(self.inputs)
        return arrays

    def run(
        self,
        seed,
        mode,
        draw_seed=None,
        intervene=None,
        on_launch=None,
        hide_values=False,
    ):
        start = time.perf_counter()
        self.load(seed, draw_seed)
        if mode == "resident":
            self.graphs[mode].replay()
            if on_launch:
                on_launch()
        elif mode in ("host", "stepped"):
            first = np.full(self.n, -1, np.int32)
            if self.debug:
                visited = np.zeros((self.n, 8), bool)
                cues = self.inputs["cues"]
            for r in range(task.TURNS):
                self.graphs[f"policy{r}"].replay()
                if mode == "host":
                    ids = self.out["ids"][r].cpu().numpy()
                    ret = host_step(
                        self.oracle,
                        self.tok,
                        r,
                        self.bits,
                        self.inputs["target"],
                        first,
                        ids,
                    )
                    if self.debug:
                        cues = lowering.debug_step(
                            self.tok,
                            self.kind,
                            self.inputs["target"],
                            ret,
                            first,
                            visited,
                            cues,
                        )
                    for key, val in ret.items():
                        self.out[key][r].copy_(torch.from_numpy(val))
                    self.first.copy_(torch.from_numpy(first))
                else:
                    self.graphs[f"env{r}"].replay()
                if hide_values:
                    if self.debug:
                        self.out["next_cues"][r].copy_(self.cues)
                    for j in np.flatnonzero(self.tok.template < 0):
                        self.out["obs"][r, :, int(j)] = int(self.tok.hex[0])
                if intervene is not None and r == 0:
                    row, column, value = intervene
                    self.out["obs"][r, row, column] = int(value)
        else:
            raise ValueError(mode)
        data = self.finish()
        elapsed = time.perf_counter() - start
        return elapsed, data


def equal(a, b):
    if a.keys() != b.keys():
        raise ValueError("different tape schema")
    for k, x in a.items():
        y = b[k]
        if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
            bad = np.argwhere(x != y)
            raise AssertionError((k, len(bad), bad[:3].tolist()))


def observe(engine, seed, ref):
    live = np.flatnonzero(ref["active"][1])
    if not len(live):
        raise AssertionError("no failed lane available")
    b = int(live[0])
    idx = int(np.flatnonzero(engine.tok.template == -16)[0])
    a = int(ref["obs"][0, b, idx])
    v = int(next(k for k in engine.tok.hex if k != a))
    delta = (b, idx, v)
    _, changed = engine.run(seed, "stepped", intervene=delta)
    if engine.oracle:
        _, other = engine.run(seed, "host", intervene=delta)
        equal(changed, other)
    assert changed["obs"][0, b, idx] == v
    assert np.array_equal(ref["ids"][0], changed["ids"][0])
    diff = np.max(np.abs(changed["logits"][1, b, 0] - ref["logits"][1, b, 0]))
    if not diff > 0:
        raise AssertionError("next logits insensitive to intervention")
    return dict(
        lane=b,
        field="expected low nibble",
        before=a,
        after=v,
        max_logit_change=float(diff),
    )


def feedback_control(engine, seed, ref):
    """Paired, equal-token negative control. Hide the three whole-program fields and restore unannotated source."""
    _, control = engine.run(seed, "stepped", hide_values=True)
    assert np.array_equal(control["ids"][0], ref["ids"][0])
    assert np.array_equal(control["result"][0], ref["result"][0])
    common = ref["active"].astype(bool) & control["active"].astype(bool)
    changed = (ref["ids"] != control["ids"]).any(-1) & common
    ok = ref["first"] > 0
    other = control["first"] > 0
    return dict(
        seed=seed,
        changed_lanes=int(changed.any(axis=0).sum()),
        compared_lanes=int(common[1].sum()),
        only_real=int((ok & ~other).sum()),
        only_control=int((other & ~ok).sum()),
        both=int((ok & other).sum()),
        neither=int((~ok & ~other & common[1]).sum()),
    )
