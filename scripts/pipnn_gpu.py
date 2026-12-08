"""
pipnn_gpu.py  -  PiPNN (Pick-in-Partitions Nearest Neighbors) in PyTorch / GPU.

Port of `pipnn_dot.hpp` (normalized dot-product variant) following the paper
"PiPNN: Ultra-Scalable Graph-Based Nearest Neighbor Indexing".

Distancias
    build  : bd(a,b) = 1 - <a,b>      (in [0,2] if vectors are normalized)
    query  : qd(a,b) = -<a,b>
    search() returns scores = <q,x>  (higher = more similar)

Pipeline (same as build_impl in C++), with all heavy work on the GPU:
    1. Sketches LSH  : S = X @ H^T                        (GEMM)
    2. Partition     : Randomized Ball Carving with multi-level fanout
                       (X_batch @ Leaders^T + topk)       (GEMM + topk)
    3. Leaf building : D = 1 - V V^T per batch of leaves   (bmm), bi-directed kNN (k=2)
    4. HashPrune     : bounded per-node reservoir, updated "online" in batches
                       of edges (dedup by hash + top-cap by distance, vectorized)
    5. Final prune   : RobustPrune (alpha) vectorized over batches of nodes
    6. Back-edges    : consolidation of reverse edges + RobustPrune
    7. Entry points  : medoid + farthest-first over a sample
    8. Search         : batched beam search over queries, on GPU

Requirements: torch (with CUDA for GPU), numpy.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

NO_ID = -1
INF = float("inf")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    dim: int = 0
    max_degree: int = 64          # R
    alpha: float = 1.2            # RobustPrune alpha
    leaf_size: int = 256          # C_max
    min_leaf_size: int = 32       # C_min
    leader_frac: float = 0.05     # P_samp
    max_leaders: int = 1000
    top_fanout: int = 10
    second_fanout: int = 3
    knn_k: int = 2
    hash_bits: int = 12           # m  (<= 16)
    reservoir_cap: int = 128      # l_max
    num_replicas: int = 1
    final_prune: bool = True
    back_edge: bool = True
    back_edge_cap: int = 256      # max. candidates per node in the back-edge pass
    k_entry: int = 12
    entry_sample: int = 3000
    beam_width: int = 128
    seed: int = 42
    normalize: bool = False       # L2-normalize the data before building
    # ---- GPU / memory ----
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    store_dtype: str = "float32"  # "float32" | "float16" (GEMM always in fp32)
    assign_batch: int = 32768     # rows per GEMM when assigning to leaders
    mem_budget: int = 512 << 20   # bytes per batch for leaves / prune
    edge_chunk: int = 1 << 24     # edges accumulated before flushing into HashPrune
    verbose: bool = True


def make_config(dim: int, n: int, **overrides) -> Config:
    """Equivalent to make_config() in the C++ code."""
    cfg = Config(dim=dim)
    if n < 100_000:
        cfg.leaf_size, cfg.min_leaf_size = 128, 16
    elif n < 500_000:
        cfg.leaf_size, cfg.min_leaf_size = 256, 32
    elif n < 5_000_000:
        cfg.leaf_size, cfg.min_leaf_size = 512, 64
    else:
        cfg.leaf_size, cfg.min_leaf_size = 1024, 128
    cfg.k_entry = min(n, 12)
    cfg.entry_sample = min(n, 3000)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Index
# ─────────────────────────────────────────────────────────────────────────────
class PiPNN:
    def __init__(self, cfg: Config):
        assert cfg.dim > 0 and 1 <= cfg.hash_bits <= 16
        self.cfg = cfg
        self.dev = torch.device(cfg.device)
        self.n = 0
        self.X: torch.Tensor | None = None       # (n,d) on device
        self.graph: torch.Tensor | None = None   # (n,R) int32, -1 = empty
        self.entries: torch.Tensor | None = None  # (k_entry,) int64

    # ------------------------------------------------------------------ utils
    def _log(self, msg: str):
        if self.cfg.verbose:
            print(f"[PiPNN] {msg}", flush=True)

    def _sync(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize(self.dev)

    def _gen(self, seed: int) -> torch.Generator:
        g = torch.Generator(device=self.dev)
        g.manual_seed(int(seed))
        return g

    def _rows(self, ids: torch.Tensor) -> torch.Tensor:
        """Row gather -> float32 (like DataView::pack)."""
        return self.X[ids].float()

    def _pair_dist(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """bd(X[a[i]], X[b[i]]) = 1 - <.,.> pairwise, in chunks."""
        out = torch.empty(a.numel(), dtype=torch.float32, device=self.dev)
        step = max(4096, (1 << 26) // max(1, self.cfg.dim))
        for i in range(0, a.numel(), step):
            xa = self._rows(a[i:i + step])
            xb = self._rows(b[i:i + step])
            out[i:i + step] = 1.0 - (xa * xb).sum(1)
        return out

    # ------------------------------------------------------------------ build
    @torch.no_grad()
    def build(self, data) -> "PiPNN":
        cfg = self.cfg
        X = torch.as_tensor(data)
        assert X.ndim == 2 and X.shape[1] == cfg.dim, "dim does not match cfg.dim"
        X = X.to(self.dev, dtype=getattr(torch, cfg.store_dtype))
        if cfg.normalize:
            X = (X.float() / (X.float().norm(dim=1, keepdim=True) + 1e-12)).to(X.dtype)
        self.X = X
        self.n = n = X.shape[0]
        d, m, R = cfg.dim, cfg.hash_bits, cfg.max_degree
        t0 = time.time()

        # 1) LSH sketches
        g = self._gen(cfg.seed)
        H = torch.randn(m, d, generator=g, device=self.dev)
        H = H / (H.norm(dim=1, keepdim=True) + 1e-9)
        self.sk = torch.empty(n, m, dtype=torch.float32, device=self.dev)
        step = max(4096, (1 << 26) // d)
        for i in range(0, n, step):
            self.sk[i:i + step] = self._rows(torch.arange(i, min(i + step, n), device=self.dev)) @ H.T
        self.pow2 = (1 << torch.arange(m, device=self.dev)).long()

        # HashPrune reservoirs (fixed memory: n * cap * 10 bytes)
        cap = cfg.reservoir_cap
        self.res_id = torch.full((n, cap), NO_ID, dtype=torch.int32, device=self.dev)
        self.res_h = torch.zeros((n, cap), dtype=torch.int16, device=self.dev)
        self.res_d = torch.full((n, cap), INF, dtype=torch.float32, device=self.dev)

        rng = self._gen(cfg.seed + 7)
        for rep in range(cfg.num_replicas):
            self._sync(); t = time.time()
            leaves = self._partition(rng)
            self._sync()
            self._log(f"replica {rep}: {len(leaves)} leaves, partitioning {time.time() - t:.1f}s")
            t = time.time()
            self._build_leaves(leaves)
            del leaves
            self._sync()
            self._log(f"replica {rep}: leaf-building + HashPrune {time.time() - t:.1f}s")

        del self.sk
        t = time.time()
        self._final_prune()
        del self.res_id, self.res_h, self.res_d
        self._sync()
        self._log(f"final prune {time.time() - t:.1f}s")

        if cfg.back_edge:
            t = time.time()
            self._back_edge_pass()
            self._sync()
            self._log(f"back-edge pass {time.time() - t:.1f}s")

        self.entries = self._diverse_entries()
        self._sync()
        self._log(f"build total {time.time() - t0:.1f}s | mean degree "
                  f"{(self.graph >= 0).sum(1).float().mean().item():.2f}")
        return self

    # ------------------------------------------------------- 2) partitioning
    def _partition(self, gen: torch.Generator) -> list[torch.Tensor]:
        """Randomized Ball Carving with multi-level fanout (rbc_recurse)."""
        cfg, dev = self.cfg, self.dev
        leaves: list[torch.Tensor] = []
        stack = [(torch.arange(self.n, device=dev), 0)]
        while stack:
            pts, depth = stack.pop()
            npts = pts.numel()
            if npts <= cfg.leaf_size:
                leaves.append(pts)
                continue

            nl = max(min(int(cfg.leader_frac * npts), cfg.max_leaders), 2)
            leaders = pts[torch.randperm(npts, generator=gen, device=dev)[:nl]]
            fanout = cfg.top_fanout if depth == 0 else (cfg.second_fanout if depth == 1 else 1)
            fanout = min(fanout, nl)

            # assign to the `fanout` nearest leaders: max dot == min (1-dot)
            L = self._rows(leaders)                                   # (nl,d)
            bs = int(max(1024, min(cfg.assign_batch, (256 << 20) // (4 * nl))))
            p2l = torch.empty(npts, fanout, dtype=torch.long, device=dev)
            for i0 in range(0, npts, bs):
                P = self._rows(pts[i0:i0 + bs])
                p2l[i0:i0 + bs] = (P @ L.T).topk(fanout, dim=1).indices

            lid = p2l.reshape(-1)                                     # (npts*fanout,)
            pid = pts.repeat_interleave(fanout)

            # orphans: buckets < C_min are distributed round-robin among the valid ones
            counts = torch.bincount(lid, minlength=nl)
            small = counts < cfg.min_leaf_size
            valid_ids = (~small).nonzero().squeeze(1)
            orphan_elem = small[lid]
            if valid_ids.numel() > 0 and bool(orphan_elem.any()):
                o_idx = orphan_elem.nonzero().squeeze(1)
                o_idx = o_idx[torch.argsort(lid[o_idx], stable=True)]
                tgt = valid_ids[torch.arange(o_idx.numel(), device=dev) % valid_ids.numel()]
                lid = lid.clone()
                lid[o_idx] = tgt
            # (if no bucket is valid they are kept as they are, unlike the C++
            #  code which drops the points in that case)

            order = torch.argsort(lid, stable=True)
            counts = torch.bincount(lid, minlength=nl).tolist()
            for ch in torch.split(pid[order], counts):
                if ch.numel() == 0:
                    continue
                ch = torch.unique(ch)          # a point must not appear twice in a leaf
                if ch.numel() <= cfg.leaf_size:
                    leaves.append(ch)
                elif ch.numel() >= npts:       # no progress (degenerate data)
                    leaves.extend(ch.split(cfg.leaf_size))
                else:
                    stack.append((ch, depth + 1))
        return leaves

    # ------------------------------------------- 3) leaf building + 4) hashprune
    def _build_leaves(self, leaves: list[torch.Tensor]):
        cfg, dev, d = self.cfg, self.dev, self.cfg.dim
        leaves = sorted((l for l in leaves if l.numel() >= 2), key=lambda t: t.numel())
        e_src, e_dst, e_dist, pending = [], [], [], 0

        def flush():
            nonlocal e_src, e_dst, e_dist, pending
            if pending:
                self._hash_update(torch.cat(e_src), torch.cat(e_dst), torch.cat(e_dist))
            e_src, e_dst, e_dist, pending = [], [], [], 0

        i, nL = 0, len(leaves)
        while i < nL:
            j = i + 1                                   # batch of leaves of similar size
            while j < nL:
                S = leaves[j].numel()
                if (j - i + 1) * S * (S + d) * 4 > cfg.mem_budget:
                    break
                j += 1
            batch = leaves[i:j]
            i = j

            ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=NO_ID)
            B, S = ids.shape
            k = min(cfg.knn_k, S - 1)
            if k < 1:
                continue
            valid = ids >= 0
            V = self._rows(ids.clamp(min=0))                       # (B,S,d)
            D = 1.0 - torch.bmm(V, V.transpose(1, 2))              # (B,S,S)  all-pairs bd
            D = D.masked_fill(torch.eye(S, dtype=torch.bool, device=dev), INF)
            D = D.masked_fill(~valid[:, None, :], INF)
            dv, nb = D.topk(k, dim=2, largest=False)               # kNN inside the leaf
            ok = torch.isfinite(dv) & valid[:, :, None]
            src = ids[:, :, None].expand(B, S, k)[ok]
            dst = ids.gather(1, nb.reshape(B, S * k)).reshape(B, S, k)[ok]
            dd = dv[ok]
            # bi-directed: s->t and t->s (D is symmetric up to rounding)
            e_src += [src, dst]
            e_dst += [dst, src]
            e_dist += [dd, dd]
            pending += 2 * src.numel()
            del V, D, dv, nb
            if pending >= cfg.edge_chunk:
                flush()
        flush()

    def _hash(self, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        """h_p(c): bit i = [sketch(c)_i >= sketch(p)_i]."""
        out = torch.empty(src.numel(), dtype=torch.long, device=self.dev)
        step = 1 << 21
        for i in range(0, src.numel(), step):
            bits = self.sk[dst[i:i + step]] >= self.sk[src[i:i + step]]
            out[i:i + step] = (bits.long() * self.pow2).sum(1)
        return out

    def _hash_update(self, src: torch.Tensor, dst: torch.Tensor, dist: torch.Tensor):
        """
        Batched HashPrune. By Theorem 3.1 (history independence) the final result
        is: per node, the best candidate of each hash bucket and, among those, the
        `cap` nearest; computed by merging the existing reservoir + the new edges.
        """
        cap, dev = self.cfg.reservoir_cap, self.dev
        keep = src != dst
        src, dst, dist = src[keep], dst[keep], dist[keep]
        if src.numel() == 0:
            return
        h = self._hash(src, dst)

        u = torch.unique(src)                                   # touched nodes (sorted)
        rid, rh, rd = self.res_id[u], self.res_h[u], self.res_d[u]
        ev = rid >= 0
        a_src = torch.cat([u[:, None].expand_as(rid)[ev], src])
        a_id = torch.cat([rid[ev].long(), dst])
        a_h = torch.cat([rh[ev].long() & 0xFFFF, h])
        a_d = torch.cat([rd[ev], dist])

        # (a) dedup by (node, hash) keeping the smallest distance
        key = (a_src << 16) | a_h
        o = torch.argsort(a_d)
        o = o[torch.sort(key[o], stable=True).indices]
        ks = key[o]
        first = torch.ones_like(ks, dtype=torch.bool)
        first[1:] = ks[1:] != ks[:-1]
        sel = o[first]
        s_src, s_id, s_h, s_d = a_src[sel], a_id[sel], a_h[sel], a_d[sel]

        # (b) per node, keep the `cap` nearest
        o = torch.argsort(s_d)
        o = o[torch.sort(s_src[o], stable=True).indices]
        s_src, s_id, s_h, s_d = s_src[o], s_id[o], s_h[o], s_d[o]
        N = s_src.numel()
        idx = torch.arange(N, device=dev)
        start = torch.ones(N, dtype=torch.bool, device=dev)
        start[1:] = s_src[1:] != s_src[:-1]
        gstart = torch.cummax(torch.where(start, idx, torch.zeros_like(idx)), 0).values
        rank = idx - gstart
        k = rank < cap

        # (c) write back (rows end up sorted by ascending distance)
        self.res_id[u] = NO_ID
        self.res_d[u] = INF
        self.res_h[u] = 0
        r_src, r_rank = s_src[k], rank[k]
        self.res_id[r_src, r_rank] = s_id[k].to(torch.int32)
        self.res_h[r_src, r_rank] = s_h[k].to(torch.int16)   # modular wrap; read back with & 0xFFFF
        self.res_d[r_src, r_rank] = s_d[k]

    # ----------------------------------------------------------- RobustPrune
    def _robust_prune_batch(self, nodes: torch.Tensor, cid: torch.Tensor,
                            cd: torch.Tensor) -> torch.Tensor:
        """
        Vectorized RobustPrune over B nodes.
        nodes (B,), cid (B,C) candidate ids (-1 = empty) SORTED by ascending cd,
        cd (B,C) distances bd(node, cand). Returns (B,R) long, -1 = empty.
        """
        cfg, dev = self.cfg, self.dev
        B, C = cid.shape
        R, alpha = cfg.max_degree, cfg.alpha
        alive = (cid >= 0) & (cid != nodes[:, None])
        V = self._rows(cid.clamp(min=0))                          # (B,C,d)
        Dcc = 1.0 - torch.bmm(V, V.transpose(1, 2))               # (B,C,C)
        del V
        out = torch.full((B, R), NO_ID, dtype=torch.long, device=dev)
        ar_b = torch.arange(B, device=dev)
        ar_c = torch.arange(C, device=dev).expand(B, C)
        for t in range(R):
            pos = ar_c.masked_fill(~alive, C).amin(1)             # first alive candidate
            has = pos < C
            if not bool(has.any()):
                break
            y = pos.clamp(max=C - 1)
            out[:, t] = torch.where(has, cid[ar_b, y], torch.full_like(y, NO_ID))
            alive[ar_b, y] = False
            kill = (alpha * Dcc[ar_b, y] < cd) & has[:, None]     # alpha*d(y,z) < d(p,z)
            alive &= ~kill
        return out

    def _prune_rows(self, nodes: torch.Tensor, cid: torch.Tensor, cd: torch.Tensor) -> torch.Tensor:
        """RobustPrune in sub-batches according to mem_budget."""
        C, d = cid.shape[1], self.cfg.dim
        B = int(max(16, self.cfg.mem_budget // (4 * C * (C + d))))
        out = []
        for i in range(0, nodes.numel(), B):
            out.append(self._robust_prune_batch(nodes[i:i + B], cid[i:i + B], cd[i:i + B]))
        return torch.cat(out) if out else torch.empty(0, self.cfg.max_degree, dtype=torch.long,
                                                     device=self.dev)

    # ------------------------------------------------------------ 5) final prune
    def _final_prune(self):
        cfg, dev, n, R = self.cfg, self.dev, self.n, self.cfg.max_degree
        self.graph = torch.full((n, R), NO_ID, dtype=torch.int32, device=dev)
        step = 1 << 16
        for a in range(0, n, step):
            b = min(a + step, n)
            nodes = torch.arange(a, b, device=dev)
            rd, o = self.res_d[a:b].sort(dim=1)
            rid = self.res_id[a:b].long().gather(1, o)
            if cfg.final_prune:
                out = self._prune_rows(nodes, rid, rd)
            else:
                out = torch.full((b - a, R), NO_ID, dtype=torch.long, device=dev)
                w = min(R, rid.shape[1])
                out[:, :w] = rid[:, :w]
            self.graph[a:b] = out.to(torch.int32)

    # ----------------------------------------------------------- 6) back-edges
    def _back_edge_pass(self):
        """
        For each v with incoming edges: candidates = current neighbors + incoming
        ones (dedup by id, sorted by distance, truncated to back_edge_cap), then
        RobustPrune. Only nodes that have at least one incoming edge are rewritten.
        """
        cfg, dev, n, R = self.cfg, self.dev, self.n, self.cfg.max_degree
        G = self.graph
        valid = G >= 0
        u = torch.arange(n, device=dev)[:, None].expand(n, R)[valid]
        v = G[valid].long()
        dist = self._pair_dist(u, v)
        has_back = torch.zeros(n, dtype=torch.bool, device=dev)
        has_back[v] = True
        # triples (node, candidate, dist): current neighbors + reverse edges
        t_node = torch.cat([u, v]).to(torch.int32)
        t_cand = torch.cat([v, u]).to(torch.int32)
        t_dist = torch.cat([dist, dist])
        del u, v, dist, valid
        C = cfg.back_edge_cap
        new_graph = G.clone()

        chunk = 1 << 16
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            m = (t_node >= a) & (t_node < b)
            nd = t_node[m].long()
            m2 = has_back[nd]
            nd = nd[m2]
            if nd.numel() == 0:
                continue
            cd_ = t_cand[m].long()[m2]
            dd_ = t_dist[m][m2]
            # dedup (node,cand) keeping min dist
            key = nd * n + cd_
            o = torch.argsort(dd_)
            o = o[torch.sort(key[o], stable=True).indices]
            ks = key[o]
            first = torch.ones_like(ks, dtype=torch.bool)
            first[1:] = ks[1:] != ks[:-1]
            sel = o[first]
            nd, cd_, dd_ = nd[sel], cd_[sel], dd_[sel]
            # order by (node, dist) and rank per node
            o = torch.argsort(dd_)
            o = o[torch.sort(nd[o], stable=True).indices]
            nd, cd_, dd_ = nd[o], cd_[o], dd_[o]
            N = nd.numel()
            idx = torch.arange(N, device=dev)
            start = torch.ones(N, dtype=torch.bool, device=dev)
            start[1:] = nd[1:] != nd[:-1]
            rank = idx - torch.cummax(torch.where(start, idx, torch.zeros_like(idx)), 0).values
            k = rank < C
            nd, cd_, dd_, rank = nd[k], cd_[k], dd_[k], rank[k]
            W = int(rank.max().item()) + 1
            dense_id = torch.full((b - a, W), NO_ID, dtype=torch.long, device=dev)
            dense_d = torch.full((b - a, W), INF, dtype=torch.float32, device=dev)
            dense_id[nd - a, rank] = cd_
            dense_d[nd - a, rank] = dd_
            rows = (dense_id[:, 0] >= 0).nonzero().squeeze(1)
            nodes = rows + a
            out = self._prune_rows(nodes, dense_id[rows], dense_d[rows])
            new_graph[nodes] = out.to(torch.int32)
        self.graph = new_graph

    # ----------------------------------------------------------- 7) entry points
    def _diverse_entries(self) -> torch.Tensor:
        cfg, dev = self.cfg, self.dev
        n = self.n
        s, k = min(cfg.entry_sample, n), min(cfg.k_entry, n)
        samp = torch.randperm(n, generator=self._gen(cfg.seed + 1), device=dev)[:s]
        S = self._rows(samp)
        Dm = 1.0 - S @ S.T
        prev = int(Dm.sum(1).argmin())                       # medoid
        sel = [prev]
        min_d = torch.full((s,), INF, device=dev)
        for _ in range(1, k):                                # farthest-first
            min_d = torch.minimum(min_d, Dm[:, prev])
            prev = int(min_d.argmax())
            sel.append(prev)
        return samp[torch.tensor(sel, device=dev)]

    # ------------------------------------------------------------------ search
    @torch.no_grad()
    def search(self, queries, k: int = 10, beam_width: int | None = None,
               batch: int = 1024):
        """Batched beam search. Returns (ids (nq,k) int64, scores (nq,k) = <q,x>)."""
        cfg, dev = self.cfg, self.dev
        Lw = max(beam_width or cfg.beam_width, k)
        Q_all = torch.as_tensor(queries).to(dev, dtype=torch.float32)
        if cfg.normalize:
            Q_all = Q_all / (Q_all.norm(dim=1, keepdim=True) + 1e-12)
        R = cfg.max_degree
        batch = int(max(16, min(batch, (512 << 20) // (4 * R * cfg.dim))))
        E = self._rows(self.entries)
        ids_out, sc_out = [], []

        for q0 in range(0, Q_all.shape[0], batch):
            q = Q_all[q0:q0 + batch]
            Q = q.shape[0]
            ar = torch.arange(Q, device=dev)
            beam_d = torch.full((Q, Lw), INF, device=dev)
            beam_id = torch.full((Q, Lw), NO_ID, dtype=torch.long, device=dev)
            expd = torch.zeros((Q, Lw), dtype=torch.bool, device=dev)

            # best entry point (as in beam_search in the C++ code)
            s_e = q @ E.T
            best_s, best_e = s_e.max(1)
            beam_d[:, 0] = -best_s
            beam_id[:, 0] = self.entries[best_e]

            while True:
                cdist = beam_d.masked_fill(expd, INF)
                j = cdist.argmin(1)
                act = torch.isfinite(cdist[ar, j])
                if not bool(act.any()):
                    break
                c = beam_id[ar, j]
                expd[ar, j] |= act
                nb = self.graph[c.clamp(min=0)].long()                       # (Q,R)
                nb = nb.masked_fill(~act[:, None], NO_ID)
                dup = (nb[:, :, None] == beam_id[:, None, :]).any(2)         # already in the beam
                ok = (nb >= 0) & ~dup
                V = self._rows(nb.clamp(min=0))                              # (Q,R,d)
                nd = -torch.bmm(V, q.unsqueeze(2)).squeeze(2)                # qd = -dot
                nd = nd.masked_fill(~ok, INF)
                all_d = torch.cat([beam_d, nd], 1)
                all_id = torch.cat([beam_id, nb.masked_fill(~ok, NO_ID)], 1)
                all_e = torch.cat([expd, torch.zeros_like(ok)], 1)
                beam_d, o = all_d.topk(Lw, dim=1, largest=False)
                beam_id = all_id.gather(1, o)
                expd = all_e.gather(1, o)

            ids_out.append(beam_id[:, :k])
            sc_out.append(-beam_d[:, :k])
        return torch.cat(ids_out), torch.cat(sc_out)

    # --------------------------------------------------------------- persistence
    def save(self, path: str):
        np.savez(path, graph=self.graph.cpu().numpy(), entries=self.entries.cpu().numpy(),
                 n=self.n, cfg=json.dumps({k: v for k, v in asdict(self.cfg).items()}))

    @classmethod
    def load(cls, path: str, data, device: str | None = None) -> "PiPNN":
        z = np.load(path, allow_pickle=False)
        cfgd = json.loads(str(z["cfg"]))
        if device:
            cfgd["device"] = device
        idx = cls(Config(**cfgd))
        X = torch.as_tensor(data).to(idx.dev, dtype=getattr(torch, idx.cfg.store_dtype))
        if idx.cfg.normalize:
            X = (X.float() / (X.float().norm(dim=1, keepdim=True) + 1e-12)).to(X.dtype)
        idx.X, idx.n = X, int(z["n"])
        idx.graph = torch.from_numpy(z["graph"]).to(idx.dev)
        idx.entries = torch.from_numpy(z["entries"]).to(idx.dev)
        return idx


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def brute_force_topk(X, Q, k: int, device: str, chunk: int = 256):
    """Exact dot-product ground truth (GEMM + topk), on GPU."""
    dev = torch.device(device)
    Xd = torch.as_tensor(X).to(dev, dtype=torch.float32)
    Qd = torch.as_tensor(Q).to(dev, dtype=torch.float32)
    out = [(Qd[i:i + chunk] @ Xd.T).topk(k, dim=1).indices for i in range(0, Qd.shape[0], chunk)]
    return torch.cat(out)


def recall_at_k(approx: torch.Tensor, exact: torch.Tensor) -> float:
    k = exact.shape[1]
    hits = (approx[:, :, None] == exact[:, None, :]).any(2).sum().item()
    return hits / (exact.shape[0] * k)


# ─────────────────────────────────────────────────────────────────────────────
# Demo:  python pipnn_gpu.py --n 200000 --dim 128
# ─────────────────────────────────────────────────────────────────────────────
def _demo():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--replicas", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    centers = rng.standard_normal((256, args.dim)).astype(np.float32)
    lab = rng.integers(0, 256, args.n)
    X = centers[lab] + 0.6 * rng.standard_normal((args.n, args.dim)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    qi = rng.choice(args.n, args.queries, replace=False)
    Q = X[qi] + 0.05 * rng.standard_normal((args.queries, args.dim)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)

    cfg = make_config(args.dim, args.n, device=args.device, num_replicas=args.replicas,
                      store_dtype="float16" if args.fp16 else "float32")
    index = PiPNN(cfg).build(X)

    gt = brute_force_topk(X, Q, 10, args.device)
    for L in (16, 32, 64, 128):
        t = time.time()
        ids, _ = index.search(Q, k=10, beam_width=L)
        index._sync()
        dt = time.time() - t
        print(f"beam={L:4d}  recall@10={recall_at_k(ids, gt):.4f}  QPS={args.queries / dt:,.0f}")


if __name__ == "__main__":
    _demo()
