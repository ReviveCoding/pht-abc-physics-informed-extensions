"""Finite order-dependent physical inference with interval mass flows.

The reference model is finite in theta and in operation orders. The physical
increment is known and triangular. State measurements with independent Gaussian
errors are used once each. This is a numerical pilot, not a certificate of real-world
model correctness. Linear-program bounds include an exact rational verification
of the solver's dual vector for the stored binary64 LP coefficients.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


@dataclass(frozen=True)
class OrderModel:
    kinds: tuple = ("A", "A", "B", "B", "B")
    amounts: tuple = (0.35, 0.55, 0.4, 0.5, 0.6)
    thetas: tuple = (0.7, 1.0, 1.3)
    prior: tuple = (0.25, 0.5, 0.25)
    sensor_sigma: float = 0.30
    failure_threshold: float = 2.75

    @property
    def k(self):
        return len(self.kinds)

    def x(self, mask):
        return sum(a for j, (kind, a) in enumerate(zip(self.kinds, self.amounts))
                   if kind == "A" and mask & (1 << j))

    def n_b(self, mask):
        return sum(kind == "B" and bool(mask & (1 << j))
                   for j, kind in enumerate(self.kinds))

    def increment(self, theta, mask, j):
        if self.kinds[j] == "A":
            return 0.0
        return self.amounts[j] * math.exp(theta * self.x(mask))

    def potential(self, theta, mask, j):
        # Not a conditional transition probability: its partition depends on theta.
        return math.exp(0.12 * theta * self.amounts[j]
                        + 0.18 * theta * self.x(mask) * (j + 1) / self.k)

    def partitions(self, theta):
        full = (1 << self.k) - 1
        suffix = {full: 1.0}
        for depth in reversed(range(self.k)):
            for mask in range(full + 1):
                if mask.bit_count() == depth:
                    suffix[mask] = math.fsum(
                        self.potential(theta, mask, j) * suffix[mask | (1 << j)]
                        for j in range(self.k) if not mask & (1 << j))
        return suffix

    def transitions(self, theta):
        suffix = self.partitions(theta)
        probs = {}
        for mask in range((1 << self.k) - 1):
            for j in range(self.k):
                if not mask & (1 << j):
                    probs[mask, j] = (self.potential(theta, mask, j)
                                      * suffix[mask | (1 << j)] / suffix[mask])
        return probs


def gaussian_interval(lo, hi, y, sigma):
    """Extrema of a location Gaussian, omitting its common density constant."""
    if sigma <= 0 or hi < lo:
        raise ValueError("Invalid Gaussian or interval.")
    nearest = min(max(y, lo), hi)
    farthest = lo if abs(lo - y) >= abs(hi - y) else hi
    low = math.exp(-0.5 * ((farthest - y) / sigma) ** 2)
    high = math.exp(-0.5 * ((nearest - y) / sigma) ** 2)
    return max(0.0, float(np.nextafter(low, -np.inf))), float(np.nextafter(high, np.inf))


def validate_observations(observations, k):
    seen = set()
    for obs in observations:
        if obs["id"] in seen:
            raise ValueError("Repeated evidence id: observations are used exactly once.")
        seen.add(obs["id"])
        if not 0 <= int(obs["step"]) <= k:
            raise ValueError("Observation checkpoint outside the operation horizon.")
    steps = [int(o["step"]) for o in observations]
    if len(set(steps)) != len(steps):
        raise ValueError("Pilot supports one sensor measurement per checkpoint.")


def exact_reference(model, observations):
    validate_observations(observations, model.k)
    by_step = {int(o["step"]): float(o["value"]) for o in observations}
    entries = []
    for theta_index, (theta, prior) in enumerate(zip(model.thetas, model.prior)):
        probs = model.transitions(theta)
        for order in itertools.permutations(range(model.k)):
            mass, z, mask = float(prior), 0.0, 0
            if 0 in by_step:
                mass *= math.exp(-0.5 * ((z - by_step[0]) / model.sensor_sigma) ** 2)
            for depth, j in enumerate(order, 1):
                mass *= probs[mask, j]
                z += model.increment(theta, mask, j)
                mask |= 1 << j
                if depth in by_step:
                    mass *= math.exp(-0.5 * ((z - by_step[depth]) / model.sensor_sigma) ** 2)
            entries.append((theta_index, order, z, mass))
    evidence = math.fsum(v[3] for v in entries)
    p_failure = math.fsum(v[3] for v in entries if v[2] >= model.failure_threshold) / evidence
    posterior_theta = [math.fsum(v[3] for v in entries if v[0] == i) / evidence
                       for i in range(len(model.thetas))]
    return {"failure_probability": p_failure, "evidence": evidence,
            "theta_posterior": posterior_theta, "entries": entries}


@dataclass
class Node:
    theta_index: int
    mask: int
    bin_index: int
    stage: str
    z_lo: float
    z_hi: float
    m_lo: float = 0.0
    m_hi: float = 0.0
    incoming: list = field(default_factory=list)
    outgoing: list = field(default_factory=list)


@dataclass
class Edge:
    parent: int
    child: int
    lower: float
    upper: float
    kind: str
    flow_lo: float = 0.0
    flow_hi: float = 0.0


@dataclass
class FlowGraph:
    nodes: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    roots: dict = field(default_factory=dict)
    terminals: list = field(default_factory=list)
    threshold: float = 0.0

    def add_edge(self, parent, child, lower, upper, kind):
        parent_node = self.nodes[parent]
        # Outward margins cover the pilot's accumulated binary64 propagation error.
        flo = max(0.0, np.nextafter(parent_node.m_lo * lower, -np.inf))
        fhi = np.nextafter(parent_node.m_hi * upper, np.inf)
        edge = Edge(parent, child, lower, upper, kind, float(flo), float(fhi))
        index = len(self.edges)
        self.edges.append(edge)
        self.nodes[parent].outgoing.append(index)
        self.nodes[child].incoming.append(index)
        self.nodes[child].m_lo = max(0., float(np.nextafter(self.nodes[child].m_lo + flo, -np.inf)))
        self.nodes[child].m_hi = float(np.nextafter(self.nodes[child].m_hi + fhi, np.inf))

    def mass_event_bounds(self):
        certain = [v for v in self.terminals if self.nodes[v].z_lo >= self.threshold]
        possible = [v for v in self.terminals if self.nodes[v].z_hi >= self.threshold]
        cset, pset = set(certain), set(possible)
        a_lo = math.fsum(self.nodes[v].m_lo for v in certain)
        complement_hi = math.fsum(self.nodes[v].m_hi for v in self.terminals if v not in cset)
        a_hi = math.fsum(self.nodes[v].m_hi for v in possible)
        complement_lo = math.fsum(self.nodes[v].m_lo for v in self.terminals if v not in pset)
        low = a_lo / (a_lo + complement_hi) if a_lo + complement_hi else 0.0
        high = a_hi / (a_hi + complement_lo) if a_hi + complement_lo else 1.0
        return max(0., low - 1e-12), min(1., high + 1e-12)


def build_graph(model, observations, h):
    if h <= 0:
        raise ValueError("Positive histogram resolution required.")
    validate_observations(observations, model.k)
    by_step = {int(o["step"]): float(o["value"]) for o in observations}
    graph = FlowGraph(threshold=model.failure_threshold)
    pre_nodes = {}
    for theta_index, (theta, prior) in enumerate(zip(model.thetas, model.prior)):
        probs = model.transitions(theta)

        def get_pre(mask, r):
            key = theta_index, mask, r
            if key not in pre_nodes:
                guard = 2e-12 * (1 + model.k + abs(h * r))
                pre_nodes[key] = len(graph.nodes)
                graph.nodes.append(Node(theta_index, mask, r, "pre",
                                        max(0., h * r - guard),
                                        h * r + model.n_b(mask) * h + guard))
            return pre_nodes[key]

        root = get_pre(0, 0)
        graph.nodes[root].m_lo = graph.nodes[root].m_hi = float(prior)
        graph.roots[root] = float(prior)
        for depth in range(model.k + 1):
            current = [(mask, r, idx) for (ti, mask, r), idx in list(pre_nodes.items())
                       if ti == theta_index and mask.bit_count() == depth]
            for mask, r, pre in current:
                src = pre
                if depth in by_step:
                    node = graph.nodes[pre]
                    lo, hi = gaussian_interval(node.z_lo, node.z_hi, by_step[depth], model.sensor_sigma)
                    src = len(graph.nodes)
                    graph.nodes.append(Node(theta_index, mask, r, "observed", node.z_lo, node.z_hi))
                    graph.add_edge(pre, src, lo, hi, "observation")
                if depth == model.k:
                    graph.terminals.append(src)
                    continue
                for j in range(model.k):
                    if not mask & (1 << j):
                        inc = model.increment(theta, mask, j)
                        child_r = r + int(math.floor(inc / h))
                        child = get_pre(mask | (1 << j), child_r)
                        p = probs[mask, j]
                        graph.add_edge(src, child, p, p, "transition")
    return graph


def _sparse(rows, n_cols):
    ri, ci, data = [], [], []
    for i, row in enumerate(rows):
        for j, value in row.items():
            if value:
                ri.append(i)
                ci.append(j)
                data.append(value)
    return coo_matrix((data, (ri, ci)), shape=(len(rows), n_cols)).tocsr()


def verified_dual_lower(c, a_eq, b_eq, a_ub, b_ub, bounds, solution):
    """Exact rational Lagrangian lower bound for the stored floating-point LP.

    All binary64 coefficients and dual components are interpreted as exact
    rationals. Nonpositive inequality multipliers are enforced. Reduced-cost
    residuals are minimized over finite variable bounds, so approximate solver
    dual feasibility cannot produce an unjustified upper/lower objective bound.
    This does not certify the physical model or transcendental evaluations.
    """
    f = Fraction.from_float
    residual = [f(float(v)) for v in c]
    base = Fraction(0)
    y = solution.eqlin.marginals
    z = np.minimum(solution.ineqlin.marginals, 0.0)
    for matrix, rhs, dual in ((a_eq, b_eq, y), (a_ub, b_ub, z)):
        for i, multiplier in enumerate(dual):
            if multiplier == 0:
                continue
            d = f(float(multiplier))
            base += d * f(float(rhs[i]))
            for offset in range(matrix.indptr[i], matrix.indptr[i + 1]):
                j = int(matrix.indices[offset])
                residual[j] -= d * f(float(matrix.data[offset]))
    for r, (lower, upper) in zip(residual, bounds):
        if lower is None or upper is None or not math.isfinite(upper):
            raise ValueError("Finite variable bounds required by dual verification.")
        base += r * f(float(lower if r >= 0 else upper))
    value = float(base)
    if f(value) > base:
        value = float(np.nextafter(value, -np.inf))
    return value


def edge_priority(graph):
    """Decision-focused deterministic pilot scheduler; no learned scheduler claim."""
    memo = {}

    def reach(v):
        if v not in memo:
            node = graph.nodes[v]
            if not node.outgoing:
                memo[v] = (float(node.z_lo >= graph.threshold), float(node.z_hi >= graph.threshold))
            else:
                child = [reach(graph.edges[e].child) for e in node.outgoing]
                memo[v] = (min(x[0] for x in child), max(x[1] for x in child))
        return memo[v]

    scores = []
    for i, edge in enumerate(graph.edges):
        node = graph.nodes[edge.parent]
        low, high = reach(edge.parent)
        score = (node.m_hi - node.m_lo + 1e-15) * (high - low)
        if edge.kind == "observation":
            score *= 1 + (edge.upper - edge.lower)
        scores.append((score, i))
    return [i for score, i in sorted(scores, reverse=True)]


def scaled_lp_retry(c, a_eq, b_eq, a_ub, b_ub, bounds):
    """Improve optimizer conditioning, then return duals in ORIGINAL units.

    x = S x_scaled and A_scaled = R A S.  Accordingly y_original = R y_scaled.
    Final certification never relies on exact floating-point equivalence of the
    scaled LP: verified_dual_lower checks these multipliers against the original
    stored coefficients and original finite variable bounds.
    """
    column_scale = np.asarray([upper if upper > 0 else 1.0 for _, upper in bounds])
    if not np.all(np.isfinite(column_scale)):
        raise ValueError("Finite scaling factors required")

    def normalize_rows(matrix, rhs):
        scaled = matrix.multiply(column_scale[None, :]).tocsr()
        maximum = np.asarray(abs(scaled).max(axis=1).toarray()).ravel()
        divisor = np.maximum(maximum, np.abs(rhs))
        row_scale = np.ones_like(divisor)
        np.divide(1., divisor, out=row_scale, where=divisor > 0)
        return scaled.multiply(row_scale[:, None]).tocsr(), rhs * row_scale, row_scale

    ae, be, re = normalize_rows(a_eq, b_eq)
    au, bu, ru = normalize_rows(a_ub, b_ub)
    result = linprog(c * column_scale, A_ub=au, b_ub=bu, A_eq=ae, b_eq=be,
                     bounds=[(lo / s, hi / s) for (lo, hi), s in zip(bounds, column_scale)],
                     method="highs", options={"dual_feasibility_tolerance": 1e-9,
                                              "primal_feasibility_tolerance": 1e-9})
    if not result.success:
        return result
    primal = result.x * column_scale
    equality_duals = result.eqlin.marginals * re
    inequality_duals = result.ineqlin.marginals * ru
    if not (np.all(np.isfinite(equality_duals)) and np.all(np.isfinite(inequality_duals))):
        return SimpleNamespace(success=False, message="Nonfinite mapped dual multipliers")
    return SimpleNamespace(success=True, message=result.message, x=primal,
                           fun=float(c @ primal),
                           eqlin=SimpleNamespace(marginals=equality_duals),
                           ineqlin=SimpleNamespace(marginals=inequality_duals))


def flow_event_bounds(graph, selected_edges=None):
    n, m = len(graph.nodes), len(graph.edges)
    selected = set(range(m)) if selected_edges is None else set(selected_edges)
    t_col = n + m
    n_cols = t_col + 1
    z_lo = math.fsum(graph.nodes[v].m_lo for v in graph.terminals)
    z_hi = math.fsum(graph.nodes[v].m_hi for v in graph.terminals)
    if z_lo <= 1e-16 or not math.isfinite(z_hi):
        lo, hi = graph.mass_event_bounds()
        return {"lower": lo, "upper": hi, "status": "weak_evidence_interval_fallback",
                "nodes": n, "edges": m, "evidence_lower": z_lo,
                "evidence_upper": z_hi, "selected_edges": 0,
                "requested_edges": len(selected), "lp_variables": 0,
                "lp_constraints": 0, "lp_solve_seconds": 0.,
                "dual_verification_seconds": 0., "scaling_retry_used": False,
                "solver_attempts": []}
    # Broad finite box for exact reduced-cost verification; interval inequalities
    # below retain the sharper scale-dependent mass bounds.
    z_lo_guard = z_lo * (1 - 1e-10)
    z_hi_guard = z_hi * (1 + 1e-10)
    bounds = [(0., node.m_hi / z_lo_guard * (1 + 1e-10)) for node in graph.nodes]
    bounds += [(0., edge.flow_hi / z_lo_guard * (1 + 1e-10)) for edge in graph.edges]
    bounds += [(1 / z_hi_guard, 1 / z_lo_guard)]
    eq, beq, ub, bub = [], [], [], []
    for i, node in enumerate(graph.nodes):
        if i in graph.roots:
            eq.append({i: 1., t_col: -graph.roots[i]})
        else:
            row = {i: 1.}
            for e in node.incoming:
                row[n + e] = -1.
            eq.append(row)
        beq.append(0.)
        ub.extend([{i: 1., t_col: -node.m_hi}, {i: -1., t_col: node.m_lo}])
        bub.extend([0., 0.])
    for i, edge in enumerate(graph.edges):
        e_col = n + i
        ub.extend([{e_col: 1., t_col: -edge.flow_hi},
                   {e_col: -1., t_col: edge.flow_lo}])
        bub.extend([0., 0.])
        if i in selected:
            if edge.lower == edge.upper:
                eq.append({e_col: 1., edge.parent: -edge.lower})
                beq.append(0.)
            else:
                ub.extend([{e_col: 1., edge.parent: -edge.upper},
                           {e_col: -1., edge.parent: edge.lower}])
                bub.extend([0., 0.])
    eq.append({i: 1. for i in graph.terminals})
    beq.append(1.)
    a_eq, a_ub = _sparse(eq, n_cols), _sparse(ub, n_cols)
    beq, bub = np.asarray(beq), np.asarray(bub)
    c_low, c_neg_high = np.zeros(n_cols), np.zeros(n_cols)
    for v in graph.terminals:
        c_low[v] = float(graph.nodes[v].z_lo >= graph.threshold)
        c_neg_high[v] = -float(graph.nodes[v].z_hi >= graph.threshold)
    start = perf_counter()
    solutions = [linprog(c, A_ub=a_ub, b_ub=bub, A_eq=a_eq, b_eq=beq,
                         bounds=bounds, method="highs",
                         options={"dual_feasibility_tolerance": 1e-9,
                                  "primal_feasibility_tolerance": 1e-9})
                 for c in (c_low, c_neg_high)]
    attempts = [{"objective": label, "unscaled_success": bool(solution.success),
                 "unscaled_message": solution.message}
                for label, solution in zip(("minimum_event", "minimum_negative_event"), solutions)]
    retry_used = False
    for i, c in enumerate((c_low, c_neg_high)):
        if not solutions[i].success:
            retry_used = True
            solutions[i] = scaled_lp_retry(c, a_eq, beq, a_ub, bub, bounds)
            attempts[i].update(scaled_success=bool(solutions[i].success),
                               scaled_message=solutions[i].message)
    solve_seconds = perf_counter() - start
    if not all(s.success for s in solutions):
        lo, hi = graph.mass_event_bounds()
        return {"lower": lo, "upper": hi, "status": "solver_failure_interval_fallback",
                "nodes": n, "edges": m, "evidence_lower": z_lo, "evidence_upper": z_hi,
                "selected_edges": 0, "requested_edges": len(selected),
                "lp_variables": n_cols, "lp_constraints": len(eq) + len(ub),
                "lp_solve_seconds": solve_seconds, "dual_verification_seconds": 0.,
                "scaling_retry_used": retry_used, "solver_attempts": attempts}
    start = perf_counter()
    low = verified_dual_lower(c_low, a_eq, beq, a_ub, bub, bounds, solutions[0])
    high = -verified_dual_lower(c_neg_high, a_eq, beq, a_ub, bub, bounds, solutions[1])
    verify_seconds = perf_counter() - start
    box_low, box_high = graph.mass_event_bounds()
    # Apply the declared model-construction numerical margin. This is not a
    # formal outward proof for transcendental evaluations. The dual correction
    # itself is exact for the stored binary64 LP coefficients.
    low = max(0., box_low, low - 1e-10)
    high = min(1., box_high, high + 1e-10)
    return {"lower": low, "upper": high, "status": "optimal_with_rational_dual_bound",
            "solver_objective_lower": float(solutions[0].fun),
            "solver_objective_upper": float(-solutions[1].fun),
            "nodes": n, "edges": m, "selected_edges": len(selected),
            "lp_variables": n_cols, "lp_constraints": len(eq) + len(ub),
            "evidence_lower": z_lo, "evidence_upper": z_hi,
            "lp_solve_seconds": solve_seconds, "dual_verification_seconds": verify_seconds,
            "scaling_retry_used": retry_used, "solver_attempts": attempts}


def common_prefix_example():
    graph = FlowGraph(threshold=0.5)
    graph.nodes = [Node(0, 0, 0, "root", 0, 0, 1, 1),
                   Node(0, 0, 0, "observed", 0, 0),
                   Node(0, 1, 0, "A", 1, 1), Node(0, 2, 0, "B", 0, 0)]
    graph.roots = {0: 1.}
    graph.add_edge(0, 1, 1., 2., "observation")
    graph.add_edge(1, 2, .5, .5, "transition")
    graph.add_edge(1, 3, .5, .5, "transition")
    graph.terminals = [2, 3]
    return {"independent_interval": list(graph.mass_event_bounds()),
            "shared_flow": flow_event_bounds(graph), "exact": 0.5}


def normalization_examples(model):
    reference = exact_reference(model, [])
    partitions = np.array([model.partitions(t)[0] for t in model.thetas])
    wrong = np.asarray(model.prior) * partitions
    wrong /= wrong.sum()
    m_b = .99 * math.exp(-4.5)
    gaussian_low = .01 * math.exp(-2) / (.01 * math.exp(-2) + m_b)
    gaussian_high = .01 / (.01 + m_b)
    refined_failure_high = m_b / (m_b + .01 * math.exp(-.005))
    return {"theta_prior": list(model.prior),
            "correct_no_observation_posterior": reference["theta_posterior"],
            "incorrect_omitted_partition_posterior": wrong.tolist(),
            "partition_functions": partitions.tolist(),
            "duplicate_evidence_once": 0.9, "duplicate_evidence_twice_incorrect": 81 / 82,
            "gaussian_interior_max_example": {
                "valid_interval": [gaussian_low, gaussian_high],
                "exact_at_state_two": gaussian_high,
                "invalid_endpoint_only_upper": gaussian_low,
                "refined_failure_upper": refined_failure_high,
                "scope": "Refinement is valid only when every retained path is reverified in [1.9,2.1]."}}


def _decision(lo, hi, maintenance_cost=.4):
    return "operate" if hi < maintenance_cost else "maintain" if lo > maintenance_cost else "unresolved"


def run_experiment(output_dir: Path, seeds: list[int]):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = OrderModel()
    rows, details, observations_all = [], [], []
    total_start = perf_counter()
    for seed in seeds:
        rng = np.random.default_rng(seed + 8401)
        theta_index = int(rng.choice(len(model.thetas), p=model.prior))
        theta = model.thetas[theta_index]
        probs = model.transitions(theta)
        order, z_at, z, mask = [], {}, 0., 0
        for depth in range(1, model.k + 1):
            available = [j for j in range(model.k) if not mask & (1 << j)]
            p = np.array([probs[mask, j] for j in available])
            j = int(rng.choice(available, p=p / p.sum()))
            order.append(j)
            z += model.increment(theta, mask, j)
            mask |= 1 << j
            z_at[depth] = z
        observations = [{"id": f"seed{seed}_checkpoint{depth}", "step": depth,
                         "value": float(z_at[depth] + rng.normal(0, model.sensor_sigma))}
                        for depth in (2, model.k)]
        observations_all.append({"seed": seed, "observations": observations,
                                 "evaluation_only_true_theta": theta,
                                 "evaluation_only_true_order": order})
        reference_start = perf_counter()
        exact = exact_reference(model, observations)
        reference_time = perf_counter() - reference_start
        p_exact = exact["failure_probability"]
        for h in (.5, .25, .125):
            start = perf_counter()
            graph = build_graph(model, observations, h)
            build_time = perf_counter() - start
            box_lo, box_hi = graph.mass_event_bounds()
            methods = [("independent_mass", {"lower": box_lo, "upper": box_hi,
                         "lp_solve_seconds": 0., "dual_verification_seconds": 0.,
                         "selected_edges": 0})]
            priority = edge_priority(graph)
            chosen = priority[:max(1, len(priority) // 4)]
            methods.append(("selected_flow", flow_event_bounds(graph, chosen)))
            methods.append(("full_flow", flow_event_bounds(graph)))
            for method, bound in methods:
                lo, hi = bound["lower"], bound["upper"]
                if not lo - 1e-9 <= p_exact <= hi + 1e-9:
                    raise AssertionError((seed, h, method, lo, p_exact, hi))
                decision = _decision(lo, hi)
                exact_decision = _decision(p_exact, p_exact)
                row = {"seed": seed, "h": h, "method": method,
                       "exact_probability": p_exact, "lower": lo, "upper": hi,
                       "width": hi - lo, "contains_reference": True,
                       "decision": decision, "exact_decision": exact_decision,
                       "resolved": decision != "unresolved",
                       "wrong_resolved_decision": decision not in ("unresolved", exact_decision),
                       "nodes": len(graph.nodes), "edges": len(graph.edges),
                       "selected_edges": bound["selected_edges"],
                       "bound_status": bound.get("status", "independent_mass_intervals"),
                       "scaling_retry_used": bound.get("scaling_retry_used", False),
                       "build_seconds": build_time,
                       "lp_seconds": bound["lp_solve_seconds"],
                       "dual_check_seconds": bound["dual_verification_seconds"],
                       "exact_enumeration_seconds": reference_time}
                rows.append(row)
                details.append({**row, "lp": bound})
    methods_summary = {}
    for method in ("independent_mass", "selected_flow", "full_flow"):
        subset = [r for r in rows if r["method"] == method]
        methods_summary[method] = {
            "cases": len(subset), "reference_containment_rate": float(np.mean([r["contains_reference"] for r in subset])),
            "mean_probability_width": float(np.mean([r["width"] for r in subset])),
            "resolved_cases": sum(r["resolved"] for r in subset),
            "wrong_resolved_decisions": sum(r["wrong_resolved_decision"] for r in subset),
            "scaling_retries": sum(r["scaling_retry_used"] for r in subset),
            "interval_fallbacks": sum("fallback" in r["bound_status"] for r in subset),
            "mean_total_seconds": float(np.mean([r["build_seconds"] + r["lp_seconds"] + r["dual_check_seconds"] for r in subset]))}
    with (output_dir / "integration_cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"branch": "integration", "status": "completed",
              "scope": "Synthetic finite theta/order reference; known triangular physics; no trained scheduler in this pilot.",
              "config": {"seeds": seeds, "operation_count": model.k, "theta": list(model.thetas),
                         "theta_prior": list(model.prior), "grid_steps": [.5, .25, .125],
                         "sensor_sigma": model.sensor_sigma, "failure_threshold": model.failure_threshold,
                         "maintenance_cost": .4, "candidate_orders_per_theta": math.factorial(model.k)},
              "methods": methods_summary,
              "common_prefix_regression": common_prefix_example(),
              "probability_contracts": normalization_examples(model),
              "observations": observations_all, "cases": details,
              "dense_graph_upper_counts": [{"K": k, "bins": 100, "nodes": 100 * 2 ** k,
                                             "edges": 100 * k * 2 ** (k - 1)} for k in (10, 15, 20)],
              "runtime_seconds": perf_counter() - total_start,
              "limitations": ["State measurements have explicitly independent Gaussian errors; they are not independent physical state increments.",
                              "No claim of calibrated real-world posterior or continuous-theta coverage.",
                              "LP dual bounds are rationally checked for stored coefficients; transcendental physical/likelihood evaluations use binary64 guards.",
                              "The selected-flow priority is deterministic; learned refinement and state-dependent nontriangular dynamics are not implemented.",
                              "Small exact enumeration can be faster than LP; timing includes rational dual verification."]}
    (output_dir / "integration_summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 29, 47])
    args = parser.parse_args()
    result = run_experiment(args.out, args.seeds)
    print(json.dumps({"branch": result["branch"], "methods": result["methods"],
                      "runtime_seconds": result["runtime_seconds"]}, indent=2))
