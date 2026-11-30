# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# E-graph based block partition generator for Ascend DynamicCVPipeline.
# Compatible with egglog >= 13.2.0 (Python 3.11+).
# Requires: pip install egglog

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Set, Tuple

CORE_OTHER = -1
CORE_CUBE = 1
CORE_VECTOR = 2

try:
    from egglog import (
        EGraph,
        Expr,
        birewrite,
        eq,
        function,
        i64,
        i64Like,
        ne,
        relation,
        rewrite,
        rule,
        ruleset,
        set_,
    )
    _HAS_EGGLOG = True
except ImportError:
    _HAS_EGGLOG = False

if _HAS_EGGLOG:
    class Seg(Expr):
        pass

    @function
    def seg_leaf(idx: i64Like, core: i64Like) -> Seg: ...

    @function
    def seg_seq(lhs: Seg, rhs: Seg) -> Seg: ...

    @function
    def seg_fuse(lhs: Seg, rhs: Seg) -> Seg: ...

    @function
    def seg_core(s: Seg) -> i64: ...

    indep = relation("indep", i64, i64)
    seg_root = relation("seg_root", Seg)

    @ruleset
    def analysis_rules(s: Seg, a: Seg, b: Seg, i: i64, c1: i64):
        yield rule(eq(s).to(seg_leaf(i, c1))).then(set_(seg_core(s)).to(c1))
        yield rule(
            eq(s).to(seg_fuse(a, b)),
            eq(seg_core(a)).to(c1),
            eq(seg_core(b)).to(c1),
        ).then(set_(seg_core(s)).to(c1))

    @ruleset
    def partition_rules(a: Seg, b: Seg, c: Seg, i: i64, j: i64, c1: i64, c2: i64):
        # One-way right-associative normalization avoids parentheses explosion.
        yield rewrite(seg_seq(seg_seq(a, b), c)).to(seg_seq(a, seg_seq(b, c)))
        yield rewrite(seg_fuse(seg_fuse(a, b), c)).to(seg_fuse(a, seg_fuse(b, c)))
        # Swap independent ops both at the tail and inside a right-nested chain.
        yield rewrite(seg_seq(seg_leaf(i, c1), seg_leaf(j, c2))).to(
            seg_seq(seg_leaf(j, c2), seg_leaf(i, c1)),
            indep(i, j),
        )
        yield rewrite(seg_seq(seg_leaf(i, c1), seg_seq(seg_leaf(j, c2), c))).to(
            seg_seq(seg_leaf(j, c2), seg_seq(seg_leaf(i, c1), c)),
            indep(i, j),
        )
        # Fuse or split adjacent same-core segments.
        yield birewrite(seg_seq(a, b)).to(
            seg_fuse(a, b),
            eq(seg_core(a)).to(c1),
            eq(seg_core(b)).to(c1),
            ne(c1).to(i64(CORE_OTHER)),
        )


def _compute_reachability(num_nodes: int, edges: List[Tuple[int, int]]) -> List[Set[int]]:
    """Compute transitive reachability sets for a directed graph."""
    adj: List[Set[int]] = [set() for _ in range(num_nodes)]
    for u, v in edges:
        if 0 <= u < num_nodes and 0 <= v < num_nodes and u != v:
            adj[u].add(v)

    reach: List[Optional[Set[int]]] = [None] * num_nodes

    def dfs(u: int, visiting: Set[int]) -> Set[int]:
        if reach[u] is not None:
            return reach[u]
        visiting.add(u)
        r: Set[int] = set(adj[u])
        for nxt in adj[u]:
            if nxt not in visiting:
                r |= dfs(nxt, visiting)
        visiting.remove(u)
        reach[u] = r
        return r

    for idx in range(num_nodes):
        if reach[idx] is None:
            dfs(idx, set())

    return [r if r is not None else set() for r in reach]


def _compute_independent_pairs(num_nodes: int, edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Return all node pairs (i, j) with i < j that have no directed path between them."""
    reach = _compute_reachability(num_nodes, edges)
    pairs: List[Tuple[int, int]] = []
    for i in range(num_nodes):
        ri = reach[i]
        for j in range(i + 1, num_nodes):
            if j not in ri and i not in reach[j]:
                pairs.append((i, j))
    return pairs


def _project_compute_dag(
    raw_ops: List[Dict[str, Any]],
    raw_edges: List[Tuple[int, int]],
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int]], List[int]]:
    """
    Project the full loop DAG onto CUBE/VECTOR compute ops (excluding CORE_OTHER
    and ops without a valid block_id), preserving all transitive dependencies
    that pass through excluded ops.

    Returns:
      - comp_ops: filtered op dicts with local idx 0..M-1 and original raw_idx
      - comp_edges: transitive dependency edges over 0..M-1
      - comp_raw_indices: mapping local_idx -> original op index in raw_ops
    """
    reach = _compute_reachability(len(raw_ops), raw_edges)
    comp_raw_indices: List[int] = [
        i
        for i, op in enumerate(raw_ops)
        if int(op.get("core", CORE_OTHER)) in (CORE_CUBE, CORE_VECTOR)
        and int(op.get("block_id", -1)) >= 0
    ]
    raw_to_comp = {raw_i: comp_i for comp_i, raw_i in enumerate(comp_raw_indices)}

    comp_ops: List[Dict[str, Any]] = []
    for comp_i, raw_i in enumerate(comp_raw_indices):
        op = raw_ops[raw_i]
        comp_ops.append(
            {
                "idx": comp_i,
                "raw_idx": raw_i,
                "core": int(op["core"]),
                "block_id": int(op["block_id"]),
                "bytes": int(op.get("bytes", 0)),
            }
        )

    comp_edges: List[Tuple[int, int]] = []
    for ci, raw_i in enumerate(comp_raw_indices):
        for raw_dst in reach[raw_i]:
            cj = raw_to_comp.get(raw_dst)
            if cj is not None and cj != ci:
                comp_edges.append((ci, cj))

    comp_edges.sort()
    return comp_ops, comp_edges, comp_raw_indices


def _build_macro_dag(
    ops: List[Dict[str, Any]],
    edges: List[Tuple[int, int]],
    max_nodes: int,
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int]], List[List[int]]]:
    """
    When the projected compute DAG has more ops than `max_nodes`, compress
    contiguous same-(block_id, core) runs into macro-nodes, then split the
    largest runs while staying within `max_nodes` so the E-graph can explore
    both finer splits and coarser merges.
    """
    if len(ops) <= max_nodes:
        macro_ops = [
            {
                "idx": i,
                "core": int(op["core"]),
                "block_id": int(op["block_id"]),
                "bytes": int(op.get("bytes", 0)),
            }
            for i, op in enumerate(ops)
        ]
        groups = [[i] for i in range(len(ops))]
        return macro_ops, edges, groups

    groups: List[List[int]] = []
    for i, op in enumerate(ops):
        core = int(op["core"])
        bid = int(op["block_id"])
        if (
            groups
            and core != CORE_OTHER
            and int(ops[groups[-1][-1]]["core"]) == core
            and int(ops[groups[-1][-1]]["block_id"]) == bid
        ):
            groups[-1].append(i)
        else:
            groups.append([i])

    while len(groups) < max_nodes:
        best_g = -1
        best_len = 1
        for gi, grp in enumerate(groups):
            if len(grp) > best_len and int(ops[grp[0]]["core"]) != CORE_OTHER:
                best_len = len(grp)
                best_g = gi
        if best_g < 0:
            break
        grp = groups[best_g]
        mid = len(grp) // 2
        groups[best_g : best_g + 1] = [grp[:mid], grp[mid:]]

    op_to_macro: Dict[int, int] = {}
    macro_ops: List[Dict[str, Any]] = []
    for mi, grp in enumerate(groups):
        for op_idx in grp:
            op_to_macro[op_idx] = mi
        macro_ops.append(
            {
                "idx": mi,
                "core": int(ops[grp[0]]["core"]),
                "block_id": int(ops[grp[0]]["block_id"]),
                "bytes": sum(int(ops[k].get("bytes", 0)) for k in grp),
            }
        )

    macro_edge_set: Set[Tuple[int, int]] = set()
    for u, v in edges:
        mu = op_to_macro.get(u)
        mv = op_to_macro.get(v)
        if mu is not None and mv is not None and mu != mv:
            macro_edge_set.add((mu, mv))

    return macro_ops, sorted(macro_edge_set), groups


def _build_right_nested_root(nodes: List[Dict[str, Any]]) -> Any:
    """
    Build the initial E-graph expression right-to-left:
      - contiguous same-(block_id, core) runs are right-nested with `seg_fuse`
      - runs are combined right-to-left with `seg_seq`
    so rewrite rules match across the entire chain from iteration 0.
    """
    runs: List[List[Dict[str, Any]]] = []
    for n in nodes:
        if (
            runs
            and n["core"] != CORE_OTHER
            and runs[-1][-1]["core"] == n["core"]
            and runs[-1][-1]["block_id"] == n["block_id"]
        ):
            runs[-1].append(n)
        else:
            runs.append([n])

    run_exprs: List[Any] = []
    for run in runs:
        expr = seg_leaf(run[-1]["idx"], run[-1]["core"])
        for k in range(len(run) - 2, -1, -1):
            expr = seg_fuse(seg_leaf(run[k]["idx"], run[k]["core"]), expr)
        run_exprs.append(expr)

    root = run_exprs[-1]
    for k in range(len(run_exprs) - 2, -1, -1):
        root = seg_seq(run_exprs[k], root)
    return root


def _serialize_egraph_json(egraph: Any) -> Dict[str, Any]:
    """Serialize an egglog EGraph to its JSON dictionary representation."""
    if hasattr(egraph, "_egraph") and hasattr(egraph._egraph, "serialize"):
        ser = egraph._egraph.serialize([])
    elif hasattr(egraph, "serialize"):
        ser = egraph.serialize([])
    elif hasattr(egraph, "_serialize"):
        ser = egraph._serialize()
    else:
        raise RuntimeError("Unsupported egglog EGraph serialization API")
    return json.loads(ser.to_json())


def _extract_int_from_node(nodes: Dict[str, Dict[str, Any]], node_id: str, depth: int = 0) -> Optional[int]:
    """Extract an integer literal from a serialized e-node, unwrapping 1-child wrappers if needed."""
    if depth > 4 or node_id not in nodes:
        return None
    node = nodes[node_id]
    op_str = str(node.get("op", "")).strip()
    try:
        return int(op_str)
    except ValueError:
        pass
    ch = node.get("children", [])
    if len(ch) == 1:
        return _extract_int_from_node(nodes, ch[0], depth + 1)
    return None


def _sample_trees_from_egraph(egraph: Any, num_samples: int) -> List[Any]:
    """
    Walk the serialized E-graph top-down from `seg_root` and sample diverse
    (Seg.seq / Seg.fuse / op) trees across internal e-classes.
    """
    data = _serialize_egraph_json(egraph)
    nodes: Dict[str, Dict[str, Any]] = data.get("nodes", {})

    by_eclass: Dict[str, List[Dict[str, Any]]] = {}
    root_eclass: Optional[str] = None
    for n in nodes.values():
        by_eclass.setdefault(n["eclass"], []).append(n)
        op_name = str(n.get("op", ""))
        ch = n.get("children", [])
        if "seg_root" in op_name and len(ch) >= 1 and ch[0] in nodes:
            root_eclass = nodes[ch[0]]["eclass"]

    if root_eclass is None:
        roots = data.get("root_eclasses") or []
        root_eclass = roots[0] if roots else None
    if root_eclass is None:
        sample_ops = sorted({str(n.get("op", "")) for n in nodes.values()})[:15]
        print(f"[AddDynamicCVPipeline] egraph debug: root_eclass not found (nodes={len(nodes)}, sample_ops={sample_ops})")
        return []

    def classify(op_name: str) -> Optional[str]:
        if "seg_leaf" in op_name:
            return "op"
        if "seg_seq" in op_name:
            return "seq"
        if "seg_fuse" in op_name:
            return "fuse"
        return None

    def sample_node(eclass: str, active: Set[str], rng: random.Random, fuse_prob: float):
        if eclass in active:
            return None
        cands: List[Tuple[str, Dict[str, Any]]] = []
        for n in by_eclass.get(eclass, ()):
            kind = classify(str(n.get("op", "")))
            if kind is not None:
                cands.append((kind, n))
        if not cands:
            return None

        rng.shuffle(cands)
        cands.sort(key=lambda x: 0 if (x[0] == "fuse" and rng.random() < fuse_prob) else 1)

        active.add(eclass)
        try:
            for kind, n in cands:
                ch = n.get("children", [])
                if kind == "op" and len(ch) >= 1:
                    val = _extract_int_from_node(nodes, ch[0])
                    if val is not None:
                        return ("op", val)
                    continue
                if kind in ("seq", "fuse") and len(ch) == 2:
                    if ch[0] not in nodes or ch[1] not in nodes:
                        continue
                    lhs = sample_node(nodes[ch[0]]["eclass"], active, rng, fuse_prob)
                    if lhs is None:
                        continue
                    rhs = sample_node(nodes[ch[1]]["eclass"], active, rng, fuse_prob)
                    if rhs is None:
                        continue
                    return (f"Seg.{kind}", lhs, rhs)
            return None
        finally:
            active.remove(eclass)

    rng = random.Random(42)
    trees: List[Any] = []
    probs = (0.2, 0.4, 0.6, 0.8, 1.0)
    for k in range(num_samples):
        t = sample_node(root_eclass, set(), rng, probs[k % len(probs)])
        if t is not None:
            trees.append(t)

    if not trees:
        root_ops = [str(n.get("op", "")) for n in by_eclass.get(root_eclass, ())]
        print(f"[AddDynamicCVPipeline] egraph debug: 0 trees sampled from root_eclass={root_eclass} "
              f"(root_ops={root_ops[:10]}, total_nodes={len(nodes)})")
    return trees


def _tree_to_block_map(tree: Any) -> Dict[int, int]:
    """Convert a sampled ('Seg.seq' / 'Seg.fuse' / 'op') tuple tree to {node_idx: block_id}."""
    block_map: Dict[int, int] = {}
    next_bid = 0

    def collect_ops(node: Any, out: List[int]) -> None:
        if node[0] == "op":
            out.append(node[1])
        else:
            collect_ops(node[1], out)
            collect_ops(node[2], out)

    def assign(node: Any) -> None:
        nonlocal next_bid
        if node[0] == "Seg.seq":
            assign(node[1])
            assign(node[2])
        else:
            members: List[int] = []
            collect_ops(node, members)
            bid = next_bid
            next_bid += 1
            for node_idx in members:
                block_map[node_idx] = bid

    assign(tree)
    return block_map


def _has_block_cycle(block_map: Dict[int, int], edges: List[Tuple[int, int]]) -> bool:
    """Return True if grouping nodes by `block_map` introduces a cycle in `edges`."""
    bids = set(block_map.values())
    adj: Dict[int, Set[int]] = {b: set() for b in bids}
    indeg: Dict[int, int] = {b: 0 for b in bids}
    for u, v in edges:
        bu = block_map.get(u)
        bv = block_map.get(v)
        if bu is not None and bv is not None and bu != bv and bv not in adj[bu]:
            adj[bu].add(bv)
            indeg[bv] += 1

    ready = [b for b, d in indeg.items() if d == 0]
    visited = 0
    while ready:
        cur = ready.pop()
        visited += 1
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    return visited != len(bids)


def _encode_ordered_sparse_block_map(
    raw_block_map: Dict[int, int],
    ordered_raw_indices: List[int],
    *,
    preserve_bid_order: bool = True,
) -> str:
    """
    Encode only listed op indices as 'op_idx:block_id'.
    When preserve_bid_order=True, compact block IDs while preserving their
    ascending order from the E-graph schedule (so swaps produce distinct maps
    and ApplyBlockMapPass forwards the exact preferred_block_order).
    """
    if preserve_bid_order:
        sorted_bids = sorted({raw_block_map[idx] for idx in ordered_raw_indices})
        remap = {bid: rank for rank, bid in enumerate(sorted_bids)}
    else:
        remap = {}
        next_id = 0
        for raw_idx in ordered_raw_indices:
            raw_bid = raw_block_map[raw_idx]
            if raw_bid not in remap:
                remap[raw_bid] = next_id
                next_id += 1
    return ",".join(f"{raw_idx}:{remap[raw_block_map[raw_idx]]}" for raw_idx in ordered_raw_indices)


def generate_egraph_block_maps(
    dag_json_path: str,
    max_candidates: int = 16,
    sat_iters: Optional[int] = None,
    max_nodes: Optional[int] = None,
) -> List[str]:
    """
    Build an E-graph over the CUBE/VECTOR projection of the dumped main mixed-loop
    DAG JSON and sample up to `max_candidates` unique, acyclic block_id maps for
    TRITON_ASCEND_CV_BLOCK_MAP.
    """
    if not _HAS_EGGLOG:
        print("[AddDynamicCVPipeline] egglog is not installed (pip install egglog); skipping E-graph search.")
        return []

    if sat_iters is None:
        try:
            sat_iters = max(1, int(os.environ.get("TRITON_ASCEND_CV_EGRAPH_ITERS", "12")))
        except ValueError:
            sat_iters = 12
    if max_nodes is None:
        try:
            max_nodes = max(4, int(os.environ.get("TRITON_ASCEND_CV_EGRAPH_MAX_NODES", "48")))
        except ValueError:
            max_nodes = 48

    with open(dag_json_path, "r", encoding="utf-8") as f:
        dag = json.load(f)

    raw_ops = dag.get("ops", [])
    raw_edges = [(int(e[0]), int(e[1])) for e in dag.get("edges", [])]
    if len(raw_ops) < 2:
        return []

    # Project onto CUBE/VECTOR compute ops so CORE_OTHER ops do not fragment chains
    # or receive re-assigned block_ids in ApplyBlockMapPass.
    comp_ops, comp_edges, comp_raw_indices = _project_compute_dag(raw_ops, raw_edges)
    if len(comp_ops) < 2:
        return []

    baseline_raw_map = {raw_i: int(raw_ops[raw_i]["block_id"]) for raw_i in comp_raw_indices}
    baseline_encoded = _encode_ordered_sparse_block_map(
        baseline_raw_map, comp_raw_indices, preserve_bid_order=False
    )

    nodes, edges, groups = _build_macro_dag(comp_ops, comp_edges, max_nodes=max_nodes)
    if len(nodes) < 2:
        return []

    egraph = EGraph()
    for i, j in _compute_independent_pairs(len(nodes), edges):
        egraph.register(indep(i64(i), i64(j)), indep(i64(j), i64(i)))

    root = _build_right_nested_root(nodes)
    egraph.register(seg_root(root))

    egraph.run((analysis_rules.saturate() + partition_rules) * sat_iters)

    trees = _sample_trees_from_egraph(egraph, num_samples=max(max_candidates * 12, 64))

    seen: Set[str] = {baseline_encoded}
    valid_maps: List[str] = []
    for tree in trees:
        macro_bmap = _tree_to_block_map(tree)
        if len(macro_bmap) != len(nodes):
            continue

        comp_bmap: Dict[int, int] = {}
        for mi, grp in enumerate(groups):
            bid = macro_bmap[mi]
            for comp_idx in grp:
                comp_bmap[comp_idx] = bid

        if len(comp_bmap) != len(comp_ops) or _has_block_cycle(comp_bmap, comp_edges):
            continue

        raw_bmap = {comp_raw_indices[ci]: bid for ci, bid in comp_bmap.items()}
        encoded = _encode_ordered_sparse_block_map(
            raw_bmap, comp_raw_indices, preserve_bid_order=True
        )
        if encoded not in seen:
            seen.add(encoded)
            valid_maps.append(encoded)
            if len(valid_maps) >= max_candidates:
                break

    return valid_maps
