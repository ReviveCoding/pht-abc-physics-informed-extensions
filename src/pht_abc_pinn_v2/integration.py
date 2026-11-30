"""Decision margins, selective flow constraints and adaptive finite-support bounds.

The original graph's numerical model construction is preserved. LP dual bounds
are rationally checked against the stored binary64 coefficients. This does not
turn binary64 exp evaluations into a formal transcendental enclosure. The
finite-support refinement is deliberately audited against exact enumeration;
it is not advertised as avoiding that enumeration in this small experiment.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog
from scipy.special import logsumexp

from pht_abc_pinn.integration import (
    OrderModel, FlowGraph, Node, _sparse, build_graph, edge_priority,
    exact_reference, flow_event_bounds, gaussian_interval, scaled_lp_retry,
    validate_observations, verified_dual_lower,
)


def margin_lp(graph, threshold, selected_edges=None, return_extrema=False):
    """Bound N-c Z directly, retaining unnormalized common masses.

    A positive evidence lower bound is required for a decision. A certified
    negative minimum gives no conclusion; a positive minimum certifies p>c.
    All constraints and independent mass bounds contain the original graph's
    uncertainty model. No ratio or Charnes-Cooper scale variable is introduced.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be a probability")
    start = perf_counter()
    n, m = len(graph.nodes), len(graph.edges)
    selected = set(range(m)) if selected_edges is None else set(selected_edges)
    if not selected.issubset(range(m)):
        raise ValueError("Unknown graph edge")
    z_lo = math.fsum(graph.nodes[v].m_lo for v in graph.terminals)
    z_hi = math.fsum(graph.nodes[v].m_hi for v in graph.terminals)
    if z_lo <= 0 or not math.isfinite(z_hi):
        return {"lower_margin": -float(threshold), "upper_margin": 1-float(threshold),
                "decision": "unresolved", "status": "nonpositive_evidence_fallback",
                "evidence_lower": z_lo, "evidence_upper": z_hi,
                "selected_edges": len(selected), "lp_variables": 0,
                "assembly_seconds": 0., "solve_seconds": 0., "verify_seconds": 0.,
                "total_seconds": perf_counter()-start}
    bounds = [(float(max(0, x.m_lo)), float(x.m_hi)) for x in graph.nodes]
    bounds += [(float(max(0, x.flow_lo)), float(x.flow_hi)) for x in graph.edges]
    eq, beq, ub, bub = [], [], [], []
    for v, node in enumerate(graph.nodes):
        if v in graph.roots:
            eq.append({v: 1.}); beq.append(graph.roots[v])
        else:
            row = {v: 1.}
            for e in node.incoming:
                row[n+e] = -1.
            eq.append(row); beq.append(0.)
    for i in sorted(selected):
        edge = graph.edges[i]
        if edge.lower == edge.upper:
            eq.append({n+i: 1., edge.parent: -edge.lower}); beq.append(0.)
        else:
            ub += [{n+i: 1., edge.parent: -edge.upper},
                   {n+i: -1., edge.parent: edge.lower}]
            bub += [0., 0.]
    ae, au = _sparse(eq, n+m), _sparse(ub, n+m)
    be, bu = np.asarray(beq), np.asarray(bub)
    lower_c, negative_upper_c = np.zeros(n+m), np.zeros(n+m)
    for v in graph.terminals:
        lower_c[v] = float(graph.nodes[v].z_lo >= graph.threshold) - threshold
        negative_upper_c[v] = threshold - float(graph.nodes[v].z_hi >= graph.threshold)
    assembly = perf_counter()-start
    solve_start = perf_counter()
    sol = []
    retry_count = 0
    for c in (lower_c, negative_upper_c):
        r = linprog(c, A_ub=au, b_ub=bu, A_eq=ae, b_eq=be, bounds=bounds,
                    method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                             "dual_feasibility_tolerance": 1e-9})
        if not r.success:
            retry_count += 1
            r = scaled_lp_retry(c, ae, be, au, bu, bounds)
        sol.append(r)
    solve_seconds = perf_counter()-solve_start
    verify_start = perf_counter()
    if all(r.success for r in sol):
        lower = verified_dual_lower(lower_c, ae, be, au, bu, bounds, sol[0])
        upper = -verified_dual_lower(negative_upper_c, ae, be, au, bu, bounds, sol[1])
        # Construction guard, separate from the exact stored-LP dual check.
        guard = 1e-10 * max(z_hi, 1e-300)
        lower -= guard; upper += guard
        status = "rational_dual_for_stored_lp"
    else:
        lower, upper = -threshold*z_hi, (1-threshold)*z_hi
        status = "solver_failure_fallback"
    decision = "maintain" if lower > 0 else "operate" if upper < 0 else "unresolved"
    result = {"lower_margin": float(lower), "upper_margin": float(upper),
              "decision": decision, "status": status,
              "evidence_lower": z_lo, "evidence_upper": z_hi,
              "selected_edges": len(selected), "lp_variables": n+m,
              "lp_constraints": len(eq)+len(ub), "assembly_seconds": assembly,
              "solve_seconds": solve_seconds, "verify_seconds": perf_counter()-verify_start,
              "total_seconds": perf_counter()-start, "scaling_retries": retry_count}
    if return_extrema and all(r.success for r in sol):
        result["extrema"] = [r.x for r in sol]
    return result


def constraint_bundles(graph):
    """Keep sibling transition equations together to preserve complementarity."""
    bundles = []
    for v, node in enumerate(graph.nodes):
        transition = [i for i in node.outgoing if graph.edges[i].kind == "transition"]
        observation = [i for i in node.outgoing if graph.edges[i].kind == "observation"]
        if transition:
            # Incoming observation plus all sibling transitions form one useful
            # common-prefix bundle. Duplicates across bundles are harmless.
            upstream = [i for i in node.incoming if graph.edges[i].kind == "observation"]
            bundles.append(tuple(sorted(set(transition+upstream))))
        if observation:
            bundles.append(tuple(observation))
    return list(dict.fromkeys(bundles))


def adaptive_flow(graph, threshold, rounds=4):
    start = perf_counter()
    bundles = constraint_bundles(graph)
    selected, trace = set(), []
    n = len(graph.nodes)
    lower, upper = -math.inf, math.inf
    priority_seconds = 0.
    for step in range(rounds+1):
        bound = margin_lp(graph, threshold, selected, return_extrema=True)
        extrema = bound.pop("extrema", [])
        lower = max(lower, bound["lower_margin"])
        upper = min(upper, bound["upper_margin"])
        bound.update(step=step, lower_margin=lower, upper_margin=upper,
                     decision="maintain" if lower>0 else "operate" if upper<0 else "unresolved",
                     cumulative_seconds=perf_counter()-start,
                     cumulative_priority_seconds=priority_seconds)
        trace.append(bound)
        if bound["decision"] != "unresolved" or len(selected) == len(graph.edges) or step == rounds:
            break
        priority_start = perf_counter()
        scores = []
        for bundle in bundles:
            remaining = [i for i in bundle if i not in selected]
            if not remaining:
                continue
            score = 0.
            for i in remaining:
                edge = graph.edges[i]
                for x in extrema:
                    score += max(x[n+i]-edge.upper*x[edge.parent],
                                 edge.lower*x[edge.parent]-x[n+i], 0.)
            # Tie-break by available mass; even a zero immediate improvement
            # can be useful together with another constraint.
            mass = sum(graph.edges[i].flow_hi for i in remaining)
            scores.append((score/max(1,len(remaining)), mass, bundle))
        scores.sort(reverse=True)
        batch = max(1, math.ceil(len(bundles)/max(1,rounds)))
        for _, _, bundle in scores[:batch]:
            selected.update(bundle)
        priority_seconds += perf_counter()-priority_start
    trace[-1]["cumulative_seconds"] = perf_counter()-start
    return trace


def complementarity_example():
    graph = FlowGraph(threshold=.5)
    graph.nodes = [Node(0,0,0,"root",0,0,1,1), Node(0,0,0,"evidence",0,0),
                   Node(0,1,0,"event",1,1), Node(0,2,0,"safe",0,0)]
    graph.roots = {0: 1.}
    graph.add_edge(0,1,1.,2.,"observation")
    graph.add_edge(1,2,.5,.5,"transition")
    graph.add_edge(1,3,.5,.5,"transition")
    graph.terminals = [2,3]
    outcomes = {}
    for name, chosen in (("none",[]),("left_only",[1]),("right_only",[2]),("both",[1,2])):
        outcomes[name] = margin_lp(graph,.4,chosen)
    return {"threshold":.4, "exact_probability":.5, "bounds":outcomes,
            "single_constraint_decision_gain":0,
            "joint_constraints_resolve":outcomes["both"]["decision"]=="maintain"}


@dataclass
class Support:
    theta_index: np.ndarray
    states: np.ndarray
    prior_mass: np.ndarray
    orders: list


def enumerate_prior_support(model):
    """Known finite prior support, without evaluating any sensor likelihood."""
    ti, states, prior, orders = [], [], [], []
    for i,(theta, mass0) in enumerate(zip(model.thetas,model.prior)):
        probs = model.transitions(theta)
        for order in itertools.permutations(range(model.k)):
            path, mask, z, mass = [0.], 0, 0., float(mass0)
            for j in order:
                mass *= probs[mask,j]
                z += model.increment(theta,mask,j)
                mask |= 1<<j
                path.append(z)
            ti.append(i); states.append(path); prior.append(mass); orders.append(order)
    return Support(np.asarray(ti),np.asarray(states),np.asarray(prior),orders)


def support_reference(support, model, observations):
    validate_observations(observations,model.k)
    log_likelihood = np.zeros(len(support.prior_mass))
    for obs in observations:
        log_likelihood -= .5*((support.states[:,int(obs["step"])]-obs["value"])/model.sensor_sigma)**2
    log_weight = np.log(support.prior_mass)+log_likelihood
    # Normalize before adding the large negative log-evidence offset back.
    # exp(log_weight-logsumexp(log_weight)) loses normalization precision when
    # every log weight is around -50,000 or lower.
    maximum = float(log_weight.max())
    relative = np.exp(log_weight-maximum)
    scaled_z = math.fsum(float(x) for x in relative)
    log_z = maximum+math.log(scaled_z)
    weights = relative/scaled_z
    event = support.states[:,-1]>=model.failure_threshold
    return {"probability":min(1.,max(0.,math.fsum(float(x) for x in weights[event]))), "log_evidence":log_z,
            "posterior_weights":weights}


def likelihood_shifts(support,model,observations):
    """A common positive scale per observation across every theta and path."""
    shifts = []
    for obs in observations:
        z = support.states[:,int(obs["step"])]
        nearest = np.clip(obs["value"],float(z.min()),float(z.max()))
        shifts.append(-.5*((nearest-obs["value"])/model.sensor_sigma)**2)
    return shifts


def cell_bounds(indices,support,model,observations,shifts):
    indices = np.asarray(indices,dtype=int)
    prior = math.fsum(float(x) for x in support.prior_mass[indices])
    log_lo,log_hi = 0.,0.
    for obs,shift in zip(observations,shifts):
        z=support.states[indices,int(obs["step"])]
        lo,hi=float(z.min()),float(z.max())
        near=np.clip(obs["value"],lo,hi)
        far=lo if abs(lo-obs["value"])>=abs(hi-obs["value"]) else hi
        log_lo += -.5*((far-obs["value"])/model.sensor_sigma)**2-shift
        log_hi += -.5*((near-obs["value"])/model.sensor_sigma)**2-shift
    # The model-construction margin is explicitly numerical, not a formal exp enclosure.
    ml=max(0.,prior*math.exp(log_lo)*(1-1e-12))
    mh=prior*math.exp(log_hi)*(1+1e-12)
    z=support.states[indices,-1]
    return {"indices":indices,"prior_mass":prior,"mass_lower":ml,"mass_upper":mh,
            "event_lower":bool(np.all(z>=model.failure_threshold)),
            "event_upper":bool(np.any(z>=model.failure_threshold)),
            "log_likelihood_spread":float(log_hi-log_lo)}


def cells_probability_bounds(cells):
    a_lo=math.fsum(c["mass_lower"] for c in cells if c["event_lower"])
    a_hi=math.fsum(c["mass_upper"] for c in cells if c["event_upper"])
    b_lo=math.fsum(c["mass_lower"] for c in cells if not c["event_upper"])
    b_hi=math.fsum(c["mass_upper"] for c in cells if not c["event_lower"])
    lo=a_lo/(a_lo+b_hi) if a_lo+b_hi>0 else 0.
    hi=a_hi/(a_hi+b_lo) if a_hi+b_lo>0 else 1.
    return max(0.,lo-1e-12),min(1.,hi+1e-12)


def split_cell(cell,support,model,observations,event_first=True):
    ids=cell["indices"]
    event=support.states[ids,-1]>=model.failure_threshold
    if event_first and event.any() and not event.all():
        return ids[~event],ids[event]
    dimensions=[int(obs["step"]) for obs in observations]+[model.k]
    # Scale by likelihood sensitivity, then split known atoms with their own
    # original prior masses. No uniform density in a cell is assumed.
    spread=np.ptp(support.states[ids][:,dimensions],axis=0)
    column=dimensions[int(np.argmax(spread))]
    ordered=ids[np.argsort(support.states[ids,column],kind="stable")]
    half=max(1,len(ordered)//2)
    return ordered[:half],ordered[half:]


def adaptive_support_bounds(support,model,observations,threshold=.4,max_cells=96,
                            event_first=True):
    validate_observations(observations,model.k)
    start=perf_counter()
    shifts=likelihood_shifts(support,model,observations)
    cells=[cell_bounds(np.flatnonzero(support.theta_index==i),support,model,observations,shifts)
           for i in range(len(model.thetas))]
    trace=[]; low,high=0.,1.; split_seconds=0.
    while True:
        lo,hi=cells_probability_bounds(cells)
        low=max(low,lo); high=min(high,hi)
        trace.append({"cells":len(cells),"lower":low,"upper":high,"width":high-low,
                      "decision":"maintain" if low>threshold else "operate" if high<threshold else "unresolved",
                      "prior_mass":math.fsum(c["prior_mass"] for c in cells),
                      "cumulative_seconds":perf_counter()-start,
                      "cumulative_split_seconds":split_seconds})
        if len(cells)>=max_cells or all(len(c["indices"])==1 for c in cells):
            break
        s=perf_counter()
        def priority(c):
            if len(c["indices"])<2:
                return -1.
            uncertainty=c["mass_upper"]-c["mass_lower"]
            if c["event_upper"]!=c["event_lower"]:
                uncertainty+=c["mass_upper"]
            return uncertainty
        selected=int(np.argmax([priority(c) for c in cells]))
        parent=cells.pop(selected)
        children=split_cell(parent,support,model,observations,event_first)
        if any(len(c)==0 for c in children):
            raise AssertionError("Empty child")
        new=[cell_bounds(ids,support,model,observations,shifts) for ids in children]
        if not math.isclose(sum(c["prior_mass"] for c in new),parent["prior_mass"],abs_tol=1e-14):
            raise AssertionError("Prior mass was not conserved")
        cells.extend(new)
        split_seconds+=perf_counter()-s
    return trace


def aggregation_audit(support,model,observations):
    columns=[int(o["step"]) for o in observations]+[model.k]
    groups={}
    for i in range(len(support.prior_mass)):
        # Exact stored-state equality plus theta and all evidence coordinates;
        # no rounding or subset-only equivalence is allowed.
        key=(int(support.theta_index[i]),*(float(z).hex() for z in support.states[i,columns]))
        groups.setdefault(key,[]).append(i)
    ref=support_reference(support,model,observations)
    event=support.states[:,-1]>=model.failure_threshold
    grouped=sum(float(ref["posterior_weights"][ids].sum()) for ids in groups.values() if event[ids[0]])
    return {"atoms":len(support.prior_mass),"exact_semantic_groups":len(groups),
            "posterior_difference":float(abs(grouped-ref["probability"])),
            "full_subset_mask_terminal_state_range":[float(support.states[:,-1].min()),float(support.states[:,-1].max())],
            "subset_only_merging_invalid":bool(np.ptp(support.states[:,-1])>0)}


def _write_csv(path,rows):
    if not rows:
        return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys); writer.writeheader(); writer.writerows(rows)


def run_experiment(output_dir:Path,seeds:list[int]):
    start=perf_counter(); output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    model=OrderModel(); rows=[]; traces=[]; observations_all=[]; audits=[]
    for seed in seeds:
        rng=np.random.default_rng(seed+9100)
        for case_index in range(4):
            ti=int(rng.choice(len(model.thetas),p=model.prior)); theta=model.thetas[ti]
            probs=model.transitions(theta); mask=0; z=0.; z_at={}
            for depth in range(1,model.k+1):
                available=[j for j in range(model.k) if not mask&(1<<j)]
                p=np.array([probs[mask,j] for j in available]); p/=p.sum()
                j=int(rng.choice(available,p=p)); z+=model.increment(theta,mask,j); mask|=1<<j; z_at[depth]=z
            observations=[{"id":f"{seed}_{case_index}_{depth}","step":depth,
                           "value":float(z_at[depth]+rng.normal(0,model.sensor_sigma))} for depth in (2,model.k)]
            case_id=f"order_{seed}_{case_index}"
            s=perf_counter(); reference=exact_reference(model,observations); exact_seconds=perf_counter()-s
            p_exact=reference["failure_probability"]
            exact_decision="maintain" if p_exact>.4 else "operate"
            observations_all.append({"case_id":case_id,"observations":observations,"exact_probability":p_exact})
            for h in (.25,.125):
                s=perf_counter(); graph=build_graph(model,observations,h); build_seconds=perf_counter()-s
                ps=perf_counter(); priority=edge_priority(graph); priority_seconds=perf_counter()-ps
                selected=priority[:max(1,len(priority)//4)]
                s=perf_counter(); cc=flow_event_bounds(graph); cc_seconds=perf_counter()-s
                base={"seed":seed,"case_id":case_id,"h":h,"exact_probability":p_exact,
                      "exact_decision":exact_decision,"exact_enumeration_seconds":exact_seconds,
                      "nodes":len(graph.nodes),"edges":len(graph.edges)}
                s=perf_counter(); box_low,box_high=graph.mass_event_bounds(); box_seconds=perf_counter()-s
                rows.append({**base,"method":"independent_mass","lower":box_low,"upper":box_high,
                             "decision":"maintain" if box_low>.4 else "operate" if box_high<.4 else "unresolved",
                             "total_seconds":build_seconds+box_seconds,"build_seconds":build_seconds,
                             "selected_edges":0,"status":"numerical_mass_enclosure"})
                rows.append({**base,"method":"normalized_full_flow","lower":cc["lower"],"upper":cc["upper"],
                             "decision":"maintain" if cc["lower"]>.4 else "operate" if cc["upper"]<.4 else "unresolved",
                             "total_seconds":build_seconds+cc_seconds,"build_seconds":build_seconds,
                             "selected_edges":cc["selected_edges"],"status":cc["status"]})
                for name,edges in (("margin_no_flow",[]),("margin_priority_quarter",selected),("margin_full_flow",None)):
                    b=margin_lp(graph,.4,edges)
                    rows.append({**base,"method":name,**b,"build_seconds":build_seconds,
                                 "total_seconds":build_seconds+b["total_seconds"]+(priority_seconds if name=="margin_priority_quarter" else 0.)})
                flow_trace=adaptive_flow(graph,.4)
                b=flow_trace[-1]
                rows.append({**base,"method":"margin_adaptive_bundles",**b,"build_seconds":build_seconds,
                             "total_seconds":build_seconds+b["cumulative_seconds"]})
                traces.append({"case_id":case_id,"h":h,"kind":"flow_bundles","trace":flow_trace})
            ss=perf_counter(); support=enumerate_prior_support(model); support_seconds=perf_counter()-ss
            audits.append({"case_id":case_id,**aggregation_audit(support,model,observations)})
            for event_first in (False,True):
                trace=adaptive_support_bounds(support,model,observations,event_first=event_first)
                name="event_likelihood_mass" if event_first else "likelihood_mass_only"
                for row in trace:
                    if not row["lower"]-1e-9<=p_exact<=row["upper"]+1e-9:
                        raise AssertionError((case_id,name,row,p_exact))
                first=next((r for r in trace if r["decision"]!="unresolved"),None)
                traces.append({"case_id":case_id,"kind":name,"reference_probability":p_exact,
                               "decision_threshold":.4,"support_build_seconds":support_seconds,"trace":trace})
                for cells in (8,16,32,64,96):
                    b=next(r for r in trace if r["cells"]>=cells)
                    rows.append({"seed":seed,"case_id":case_id,"method":name,"cells":b["cells"],
                                 "exact_probability":p_exact,"exact_decision":exact_decision,**b,
                                 "total_seconds":support_seconds+b["cumulative_seconds"],
                                 "first_resolved_cells":first["cells"] if first else None,
                                 "first_resolved_seconds":support_seconds+first["cumulative_seconds"] if first else None,
                                 "exact_enumeration_seconds":exact_seconds})
    for row in rows:
        row["resolved"]=row["decision"]!="unresolved"
        row["wrong_resolved_decision"]=row["resolved"] and row["decision"]!=row["exact_decision"]
        if row["wrong_resolved_decision"]:
            raise AssertionError(row)
    summary={}
    for method in sorted({r["method"] for r in rows}):
        group=[r for r in rows if r["method"]==method]
        summary[method]={"rows":len(group),"independent_observation_cases":len({r["case_id"] for r in group}),
                         "resolved_rows":sum(r["resolved"] for r in group),
                         "wrong_resolved_decisions":sum(r["wrong_resolved_decision"] for r in group),
                         "mean_total_seconds":float(np.mean([r["total_seconds"] for r in group])),
                         "mean_exact_enumeration_seconds":float(np.mean([r["exact_enumeration_seconds"] for r in group]))}
    # Stable log arithmetic protects a finite reference under extremely unlikely evidence.
    support=enumerate_prior_support(model)
    remote=[{"id":"remote","step":model.k,"value":100.}]
    remote_ref=support_reference(support,model,remote)
    remote_trace=adaptive_support_bounds(support,model,remote,max_cells=96)
    result={"branch":"integration","status":"completed","config":{"data_seeds":seeds,
            "cases_per_seed":4,"threshold":.4,"graph_h":[.25,.125],"adaptive_max_cells":96},
            "methods":summary,"observations":observations_all,"aggregation_audit":audits,
            "complementarity":complementarity_example(),
            "remote_evidence":{"log_evidence":remote_ref["log_evidence"],"reference_probability":remote_ref["probability"],
                               "final_bound":remote_trace[-1],"common_likelihood_scaling":True},
            "runtime_seconds":perf_counter()-start,
            "limitations":["Finite known order model, 360 atoms; support refinement enumerates these atoms and is not a scalability result.",
                           "Direct decision margins certify a threshold decision only, not a full probability interval.",
                           "Rational LP checks apply to stored coefficients; physical exp and Gaussian construction retain numerical guards.",
                           "Adaptive selection adds valid constraints but is not an optimal value-of-computation policy.",
                           "Multiple grid sizes, partitions and methods share 12 observation cases and are not independent repeats.",
                           "All end-to-end timing includes graph/support construction, priorities, matrix assembly, LP solve and verification."]}
    _write_csv(output_dir/"cases.csv",rows)
    (output_dir/"refinement_traces.json").write_text(json.dumps(traces,indent=2,allow_nan=False))
    (output_dir/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("--out",type=Path,default=Path("results/v2/integration"))
    p.add_argument("--seeds",type=int,nargs="+",default=[101,202,303]); a=p.parse_args()
    result=run_experiment(a.out,a.seeds)
    print(json.dumps({"branch":result["branch"],"methods":result["methods"],"runtime_seconds":result["runtime_seconds"]},indent=2))
