#!/usr/bin/env python3
"""Huawei Schedule Task 2 solver.

The program solves only the communication resource joint allocation task.  It
reads one case from stdin and prints exactly T + N output lines.

Problem model used here:
- One beam set is chosen for each subband; total selected beams over all
  subbands must not exceed beamMaxNum.
- Each output user line lists (subband_id, res_id) pairs assigned to the user.
- Users sharing one resource block must be either a non-empty subset of one MU
  group, or exactly one SU/solo user.  SU users never share.
- Per-resource rate follows the official FSE formula and boundary mapping.
- Objective is sum_i min(buffer_i, accumulated_capacity_i).

The solver is deterministic.  It keeps a validated best-so-far solution and
falls back to the empty schedule if anything unexpected happens.
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class SolverConfig:
    soft_time_limit: float = 0.18
    safety_margin: float = 0.02
    max_candidates: int = 24
    max_evaluations: int = 4
    important_users: int = 8
    candidate_base_sizes: Tuple[int, ...] = (1, 2, 3, 4, 6)
    proxy_depth: int = 2
    eval_plans: Tuple[Tuple[int, int], ...] = ((0, 0), (3, 1))
    add_pair_unions: bool = False
    extra_global_start: bool = False
    refine_single_subband: bool = False
    refine_trials: int = 8
    proxy_mode: int = 0
    refine_pair_subband: bool = False
    pair_refine_trials: int = 8
    use_global_schedule: int = 0
    add_complement_candidates: bool = False
    add_full_depth_start: bool = False
    waste_tiebreak: bool = False
    ultra_safe_swap: bool = False
    ultra_safe_trials: int = 4
    assignment_refine_passes: int = 0
    beam_mutation_search: bool = False
    beam_mutation_trials: int = 8
    mutation_top_beams: int = 8


@dataclass
class SolverProfile:
    candidate_count: int = 0
    evaluation_count: int = 0
    stage_times: Dict[str, float] = field(default_factory=dict)
    final_score: float = 0.0
    valid: bool = False


DEFAULT_CONFIG = SolverConfig()
PROFILE_TO_STDERR = os.environ.get("SCHEDULE_PROFILE", "0") == "1"
BEST_CONFIG = replace(
    DEFAULT_CONFIG,
    max_candidates=32,
    max_evaluations=7,
    important_users=12,
    add_pair_unions=True,
    candidate_base_sizes=(1, 2, 3, 4, 6, 8),
    refine_single_subband=True,
    refine_pair_subband=True,
    ultra_safe_swap=True,
    assignment_refine_passes=6,
    add_full_depth_start=True,
)


@dataclass
class Problem:
    P: int
    N: int
    K: int
    T: int
    beam_max: int
    mu_groups: List[List[int]]
    su_users: List[int]
    cap: List[List[float]]
    buffers: List[int]
    sinr: List[float]
    subband_res: List[List[int]]
    res_to_subband: List[int]
    user_mu: List[int]
    is_su: List[bool]
    cap_sum: List[float]
    log_cap_sum: List[float]
    group_users: List[List[int]]
    solo_users: List[int]


@dataclass
class Solution:
    beams: List[Tuple[int, ...]]
    # assign[res_id] is a tuple of 0-based users assigned to this 1-based res.
    assign: List[Tuple[int, ...]]
    score: float = 0.0


def parse_problem(data: str) -> Problem:
    toks = data.split()
    it = iter(toks)
    P = int(next(it))
    N = int(next(it))
    K = int(next(it))
    T = int(next(it))
    beam_max = int(next(it))
    M = int(next(it))
    mu_groups: List[List[int]] = []
    user_mu = [-1] * N
    for gi in range(M):
        cnt = int(next(it))
        users = [int(next(it)) - 1 for _ in range(cnt)]
        mu_groups.append(users)
        for u in users:
            if 0 <= u < N:
                user_mu[u] = gi
    su_cnt = int(next(it))
    su_users = [int(next(it)) - 1 for _ in range(su_cnt)]
    is_su = [False] * N
    for u in su_users:
        if 0 <= u < N:
            is_su[u] = True

    cap: List[List[float]] = []
    for _ in range(N):
        cap.append([float(next(it)) for _ in range(P)])
    buffers: List[int] = []
    sinr: List[float] = []
    for _ in range(N):
        buffers.append(int(float(next(it))))
        sinr.append(float(next(it)))

    subband_res: List[List[int]] = []
    res_to_subband = [-1] * (K + 1)
    for t in range(T):
        cnt = int(next(it))
        res_list = [int(next(it)) for _ in range(cnt)]
        subband_res.append(res_list)
        for r in res_list:
            if 1 <= r <= K:
                res_to_subband[r] = t

    cap_sum = [sum(row) for row in cap]
    log_cap_sum = [10.0 * math.log10(x) if x > 0 else 1e9 for x in cap_sum]
    group_users = [list(g) for g in mu_groups]
    covered = set(su_users)
    for g in mu_groups:
        covered.update(g)
    # Users not explicitly in MU or SU are treated as solo users for safety.
    solo_users = sorted(set(su_users) | {u for u in range(N) if u not in covered})
    for u in solo_users:
        is_su[u] = True
    return Problem(
        P=P,
        N=N,
        K=K,
        T=T,
        beam_max=beam_max,
        mu_groups=mu_groups,
        su_users=su_users,
        cap=cap,
        buffers=buffers,
        sinr=sinr,
        subband_res=subband_res,
        res_to_subband=res_to_subband,
        user_mu=user_mu,
        is_su=is_su,
        cap_sum=cap_sum,
        log_cap_sum=log_cap_sum,
        group_users=group_users,
        solo_users=solo_users,
    )


def fse_to_rate(fse: float) -> int:
    if fse <= -10.0:
        return 0
    if fse <= 0.0:
        return 8
    if fse <= 3.0:
        return 24
    if fse <= 10.0:
        return 90
    if fse <= 15.0:
        return 120
    if fse <= 20.0:
        return 162
    return 222


def make_empty_solution(pb: Problem) -> Solution:
    return Solution(beams=[tuple() for _ in range(pb.T)], assign=[tuple() for _ in range(pb.K + 1)], score=0.0)


def rates_for_beamset(pb: Problem, beamset: Tuple[int, ...]) -> List[List[int]]:
    """rates[user][q] for q=1..max_group_size. q=0 is unused."""
    max_q = max([1] + [len(g) for g in pb.group_users])
    rates = [[0] * (max_q + 1) for _ in range(pb.N)]
    if not beamset:
        return rates
    selected = [0.0] * pb.N
    for u in range(pb.N):
        total = 0.0
        row = pb.cap[u]
        for b in beamset:
            total += row[b]
        selected[u] = total
    for u in range(pb.N):
        if selected[u] <= 0.0 or pb.cap_sum[u] <= 0.0:
            continue
        gain_term = 10.0 * math.log10(selected[u]) - pb.log_cap_sum[u]
        for q in range(1, max_q + 1):
            fse = pb.sinr[u] - 10.0 * math.log10(q) + gain_term
            rates[u][q] = fse_to_rate(fse)
    return rates


def score_solution(pb: Problem, sol: Solution) -> float:
    caps = [0.0] * pb.N
    rate_cache: Dict[Tuple[int, ...], List[List[int]]] = {}
    for r in range(1, pb.K + 1):
        users = sol.assign[r]
        if not users:
            continue
        t = pb.res_to_subband[r]
        if t < 0:
            continue
        beams = sol.beams[t]
        rates = rate_cache.get(beams)
        if rates is None:
            rates = rates_for_beamset(pb, beams)
            rate_cache[beams] = rates
        q = len(users)
        for u in users:
            if q < len(rates[u]):
                caps[u] += rates[u][q]
    return sum(min(float(pb.buffers[u]), caps[u]) for u in range(pb.N))


def choose_best_users_for_caps(
    pb: Problem,
    rates: List[List[int]],
    caps_without_resource: Sequence[float],
) -> Tuple[float, Tuple[int, ...]]:
    """Best legal user set for one resource under current global capacities."""
    best_gain = 0.0
    best_users: Tuple[int, ...] = tuple()

    for u in range(pb.N):
        remaining = float(pb.buffers[u]) - caps_without_resource[u]
        rate = rates[u][1]
        if remaining <= 0.0 or rate <= 0:
            continue
        gain = min(remaining, float(rate))
        if gain > best_gain + 1e-9:
            best_gain = gain
            best_users = (u,)

    for group in pb.group_users:
        gsize = len(group)
        for q in range(2, gsize + 1):
            vals: List[Tuple[float, int]] = []
            for u in group:
                remaining = float(pb.buffers[u]) - caps_without_resource[u]
                rate = rates[u][q]
                if remaining <= 0.0 or rate <= 0:
                    continue
                vals.append((min(remaining, float(rate)), u))
            if len(vals) < q:
                continue
            vals.sort(key=lambda x: (-x[0], x[1]))
            chosen = vals[:q]
            gain = sum(x[0] for x in chosen)
            users = tuple(sorted(u for _, u in chosen))
            if gain > best_gain + 1e-9:
                best_gain = gain
                best_users = users
    return best_gain, best_users


def refine_resource_assignments(
    pb: Problem,
    sol: Solution,
    passes: int,
    precomputed_rates: Optional[Dict[Tuple[int, ...], List[List[int]]]] = None,
    deadline: Optional[float] = None,
) -> Solution:
    if passes <= 0:
        return sol
    beams = [tuple(b) for b in sol.beams]
    assign = list(sol.assign)
    rate_cache: Dict[Tuple[int, ...], List[List[int]]]
    if precomputed_rates is None:
        rate_cache = {}
    else:
        rate_cache = dict(precomputed_rates)

    def get_rates(beamset: Tuple[int, ...]) -> List[List[int]]:
        rates = rate_cache.get(beamset)
        if rates is None:
            rates = rates_for_beamset(pb, beamset)
            rate_cache[beamset] = rates
        return rates

    caps = [0.0] * pb.N
    for r in range(1, pb.K + 1):
        users = assign[r]
        if not users:
            continue
        t = pb.res_to_subband[r]
        if t < 0 or not beams[t]:
            assign[r] = tuple()
            continue
        rates = get_rates(beams[t])
        q = len(users)
        for u in users:
            caps[u] += rates[u][q]

    resources = [r for r in range(1, pb.K + 1) if pb.res_to_subband[r] >= 0 and beams[pb.res_to_subband[r]]]
    for pass_idx in range(passes):
        if deadline is not None and time.perf_counter() > deadline:
            break
        changed = False
        ordered = resources if pass_idx % 2 == 0 else list(reversed(resources))
        for r in ordered:
            if deadline is not None and time.perf_counter() > deadline:
                break
            t = pb.res_to_subband[r]
            rates = get_rates(beams[t])
            old_users = assign[r]
            if old_users:
                q_old = len(old_users)
                for u in old_users:
                    caps[u] -= rates[u][q_old]
                    if abs(caps[u]) < 1e-9:
                        caps[u] = 0.0

            _, new_users = choose_best_users_for_caps(pb, rates, caps)
            if new_users:
                q_new = len(new_users)
                for u in new_users:
                    caps[u] += rates[u][q_new]
            if new_users != old_users:
                assign[r] = new_users
                changed = True
            elif old_users:
                assign[r] = old_users

        if not changed or (deadline is not None and time.perf_counter() > deadline):
            break

    refined = Solution(beams=beams, assign=[tuple(x) for x in assign])
    refined.score = score_solution(pb, refined)
    return refined


def validate_solution(pb: Problem, sol: Solution) -> Tuple[bool, str]:
    if len(sol.beams) != pb.T or len(sol.assign) != pb.K + 1:
        return False, "wrong solution dimensions"
    used_beams = 0
    for t, beams in enumerate(sol.beams):
        if len(beams) != len(set(beams)):
            return False, "duplicate beam in subband"
        for b in beams:
            if b < 0 or b >= pb.P:
                return False, "beam id out of range"
        used_beams += len(beams)
    if used_beams > pb.beam_max:
        return False, "beam budget exceeded"

    user_seen = [set() for _ in range(pb.N)]
    for r in range(1, pb.K + 1):
        users = sol.assign[r]
        if len(users) != len(set(users)):
            return False, "duplicate user on resource"
        t = pb.res_to_subband[r]
        if users and (t < 0 or not sol.beams[t]):
            return False, "scheduled resource has empty subband beam set"
        for u in users:
            if u < 0 or u >= pb.N:
                return False, "user id out of range"
            if r in user_seen[u]:
                return False, "user receives same resource twice"
            user_seen[u].add(r)
        if not users:
            continue
        if len(users) == 1:
            continue
        if any(pb.is_su[u] for u in users):
            return False, "SU shared with another user"
        group = pb.user_mu[users[0]]
        if group < 0:
            return False, "non-MU user shared"
        if any(pb.user_mu[u] != group for u in users):
            return False, "different MU groups share resource"
    return True, "ok"


def parse_output_solution(pb: Problem, text: str) -> Solution:
    lines = [line.strip() for line in text.splitlines() if line.strip() != ""]
    if len(lines) != pb.T + pb.N:
        raise ValueError("wrong output line count")
    beams: List[Tuple[int, ...]] = []
    for t in range(pb.T):
        parts = [int(x) for x in lines[t].split()]
        if not parts:
            raise ValueError("empty beam line")
        cnt = parts[0]
        if cnt != len(parts) - 1:
            raise ValueError("beam count mismatch")
        beams.append(tuple(sorted(x - 1 for x in parts[1:])))
    assign: List[List[int]] = [[] for _ in range(pb.K + 1)]
    for u in range(pb.N):
        parts = [int(x) for x in lines[pb.T + u].split()]
        if not parts:
            raise ValueError("empty user line")
        cnt = parts[0]
        if len(parts) != 1 + 2 * cnt:
            raise ValueError("resource count mismatch")
        seen = set()
        for j in range(cnt):
            sub = parts[1 + 2 * j] - 1
            res = parts[2 + 2 * j]
            if not (0 <= sub < pb.T and 1 <= res <= pb.K):
                raise ValueError("subband/resource out of range")
            if pb.res_to_subband[res] != sub:
                raise ValueError("resource not in declared subband")
            if res in seen:
                raise ValueError("duplicate resource for user")
            seen.add(res)
            assign[res].append(u)
    return Solution(beams=beams, assign=[tuple(x) for x in assign])


def solution_to_output(pb: Problem, sol: Solution) -> str:
    lines: List[str] = []
    for beams in sol.beams:
        if not beams:
            lines.append("0")
        else:
            one_based = [str(b + 1) for b in beams]
            lines.append(str(len(one_based)) + " " + " ".join(one_based))
    user_res: List[List[Tuple[int, int]]] = [[] for _ in range(pb.N)]
    for r in range(1, pb.K + 1):
        t = pb.res_to_subband[r]
        for u in sol.assign[r]:
            user_res[u].append((t + 1, r))
    for u in range(pb.N):
        pairs = sorted(user_res[u], key=lambda x: (x[0], x[1]))
        if not pairs:
            lines.append("0")
        else:
            flat: List[str] = []
            for sub, res in pairs:
                flat.append(str(sub))
                flat.append(str(res))
            lines.append(str(len(pairs)) + " " + " ".join(flat))
    return "\n".join(lines) + "\n"


def top_beams_for_scores(scores: Sequence[float], sizes: Sequence[int], P: int) -> List[Tuple[int, ...]]:
    order = sorted(range(P), key=lambda b: (-scores[b], b))
    out = []
    for size in sizes:
        s = min(size, P)
        if s > 0:
            out.append(tuple(sorted(order[:s])))
    return out


def generate_candidates(pb: Problem, config: SolverConfig) -> List[Tuple[int, ...]]:
    max_size = min(pb.P, max(0, pb.beam_max))
    if max_size == 0:
        return [tuple()]
    sizes = sorted(set(config.candidate_base_sizes) | {max_size})
    sizes = [s for s in sizes if 1 <= s <= max_size]
    cand = {tuple()}
    for b in range(pb.P):
        cand.add((b,))

    weighted = [0.0] * pb.P
    for u in range(pb.N):
        w = max(1.0, float(pb.buffers[u])) * (1.0 + max(-20.0, min(30.0, pb.sinr[u])) / 30.0)
        for b, c in enumerate(pb.cap[u]):
            weighted[b] += w * c
    for c in top_beams_for_scores(weighted, sizes, pb.P):
        cand.add(c)

    important = sorted(range(pb.N), key=lambda u: (-pb.buffers[u], -pb.sinr[u], u))[: min(pb.N, config.important_users)]
    for u in important:
        row = pb.cap[u]
        for c in top_beams_for_scores(row, sizes[:4], pb.P):
            cand.add(c)

    for group in pb.group_users:
        scores = [0.0] * pb.P
        for u in group:
            for b, c in enumerate(pb.cap[u]):
                scores[b] += max(1.0, pb.buffers[u]) * c
        for c in top_beams_for_scores(scores, sizes, pb.P):
            cand.add(c)

    if config.add_pair_unions:
        top_users = important[: min(6, len(important))]
        for i in range(len(top_users)):
            for j in range(i + 1, len(top_users)):
                u1 = top_users[i]
                u2 = top_users[j]
                top1 = top_beams_for_scores(pb.cap[u1], sizes[:3], pb.P)
                top2 = top_beams_for_scores(pb.cap[u2], sizes[:3], pb.P)
                if top1 and top2:
                    merged = tuple(sorted(set(top1[-1]) | set(top2[-1])))
                    if len(merged) <= max_size:
                        cand.add(merged)

    if config.add_complement_candidates:
        covered = [0.0] * pb.N
        chosen: List[int] = []
        for _ in range(min(max_size, 6)):
            best_b = -1
            best_v = 0.0
            for b in range(pb.P):
                if b in chosen:
                    continue
                v = 0.0
                for u in range(pb.N):
                    need = max(0.05, 1.0 - covered[u])
                    v += max(1.0, float(pb.buffers[u])) * need * pb.cap[u][b]
                if v > best_v:
                    best_v = v
                    best_b = b
            if best_b < 0:
                break
            chosen.append(best_b)
            for u in range(pb.N):
                denom = max(1e-9, max(pb.cap[u]))
                covered[u] = min(1.0, covered[u] + pb.cap[u][best_b] / denom)
            for size in sizes[:4]:
                if size <= len(chosen):
                    cand.add(tuple(sorted(chosen[:size])))

    ordered = sorted(cand, key=lambda x: (len(x), x))
    if len(ordered) <= config.max_candidates:
        return ordered
    # Keep empty, all singletons, then highest proxy candidates.
    def proxy(s: Tuple[int, ...]) -> float:
        if not s:
            return 0.0
        return sum(weighted[b] for b in s) / math.sqrt(len(s))

    fixed = [s for s in ordered if len(s) <= 1]
    rest = [s for s in ordered if len(s) > 1]
    rest.sort(key=lambda s: (-proxy(s), len(s), s))
    selected = fixed + rest[: max(0, config.max_candidates - len(fixed))]
    return sorted(set(selected), key=lambda x: (len(x), x))


def choose_best_mode(pb: Problem, rates: List[List[int]], remaining: List[float], strategy: int) -> Tuple[float, Tuple[int, ...]]:
    best_gain = 0.0
    best_users: Tuple[int, ...] = tuple()

    def adjusted_gain(users: List[int], gain: float) -> float:
        if strategy == 1:
            # Slightly favor serving users with larger unsatisfied buffers.
            return gain + 0.015 * sum(remaining[u] / max(1.0, pb.buffers[u]) for u in users)
        if strategy == 2:
            return gain + 0.01 * sum(rates[u][len(users)] for u in users)
        return gain

    for u in pb.solo_users:
        rate = rates[u][1]
        if rate <= 0 or remaining[u] <= 0:
            continue
        gain = min(remaining[u], float(rate))
        key = adjusted_gain([u], gain)
        if key > best_gain + 1e-9:
            best_gain = key
            best_users = (u,)

    for group in pb.group_users:
        gsize = len(group)
        for q in range(1, gsize + 1):
            vals: List[Tuple[float, int]] = []
            for u in group:
                rate = rates[u][q]
                if rate <= 0 or remaining[u] <= 0:
                    continue
                vals.append((min(remaining[u], float(rate)), u))
            if not vals:
                continue
            vals.sort(key=lambda x: (-x[0], x[1]))
            chosen = vals[: min(q, len(vals))]
            if not chosen:
                continue
            gain = sum(x[0] for x in chosen)
            users = [u for _, u in chosen]
            key = adjusted_gain(users, gain)
            if key > best_gain + 1e-9:
                best_gain = key
                best_users = tuple(sorted(users))
    # The returned gain is used only for positivity; exact score is recomputed.
    return best_gain, best_users


def choose_best_mode_waste(pb: Problem, rates: List[List[int]], remaining: List[float], strategy: int) -> Tuple[float, Tuple[int, ...]]:
    best_key = -1e100
    best_gain = 0.0
    best_users: Tuple[int, ...] = tuple()

    def consider(users: List[int]) -> None:
        nonlocal best_key, best_gain, best_users
        q = len(users)
        gain = 0.0
        waste = 0.0
        scarce = 0.0
        weak = 1e9
        for u in users:
            rate = float(rates[u][q])
            g = min(remaining[u], rate)
            gain += g
            waste += max(0.0, rate - g)
            scarce += remaining[u] / max(1.0, float(pb.buffers[u]))
            if g < weak:
                weak = g
        if gain <= 0.0:
            return
        # Actual gain dominates; waste and scarcity only break close ties.
        key = gain - 0.01 * waste + 0.01 * scarce + 0.001 * weak
        if strategy == 1:
            key += 0.01 * scarce
        if key > best_key + 1e-9:
            best_key = key
            best_gain = gain
            best_users = tuple(sorted(users))

    for u in pb.solo_users:
        if rates[u][1] > 0 and remaining[u] > 0:
            consider([u])
    for group in pb.group_users:
        gsize = len(group)
        for q in range(1, gsize + 1):
            vals: List[Tuple[float, int]] = []
            for u in group:
                rate = rates[u][q]
                if rate <= 0 or remaining[u] <= 0:
                    continue
                vals.append((min(remaining[u], float(rate)), u))
            vals.sort(key=lambda x: (-x[0], x[1]))
            if vals:
                consider([u for _, u in vals[: min(q, len(vals))]])
    return best_gain, best_users


def schedule_resources(
    pb: Problem,
    beams: List[Tuple[int, ...]],
    order_kind: int,
    strategy: int,
    precomputed_rates: Optional[Dict[Tuple[int, ...], List[List[int]]]] = None,
) -> Solution:
    remaining = [float(x) for x in pb.buffers]
    assign: List[Tuple[int, ...]] = [tuple() for _ in range(pb.K + 1)]
    if precomputed_rates is None:
        rate_cache = {b: rates_for_beamset(pb, b) for b in set(beams)}
    else:
        rate_cache = precomputed_rates

    subbands = list(range(pb.T))
    if order_kind == 1:
        subbands.sort(key=lambda t: (-len(pb.subband_res[t]), t))
    elif order_kind == 2:
        subbands.sort(key=lambda t: (len(pb.subband_res[t]), t))
    elif order_kind == 3:
        subbands.sort(key=lambda t: (-len(beams[t]), -len(pb.subband_res[t]), t))
    elif order_kind == 4:
        subbands.sort(key=lambda t: (len(beams[t]) == 0, -len(beams[t]), t))

    for t in subbands:
        if not beams[t]:
            continue
        rates = rate_cache[beams[t]]
        res_list = list(pb.subband_res[t])
        if order_kind % 2 == 1:
            res_list = list(reversed(res_list))
        for r in res_list:
            if strategy == 3:
                _, users = choose_best_mode_waste(pb, rates, remaining, 0)
            else:
                _, users = choose_best_mode(pb, rates, remaining, strategy)
            if not users:
                continue
            q = len(users)
            real_gain = 0.0
            for u in users:
                rate = rates[u][q]
                g = min(remaining[u], float(rate))
                if g > 0:
                    remaining[u] -= g
                    real_gain += g
            if real_gain > 0:
                assign[r] = users
    sol = Solution(beams=[tuple(b) for b in beams], assign=assign)
    sol.score = score_solution(pb, sol)
    return sol


def schedule_resources_global(
    pb: Problem,
    beams: List[Tuple[int, ...]],
    mode: int,
    strategy: int,
    precomputed_rates: Optional[Dict[Tuple[int, ...], List[List[int]]]] = None,
) -> Solution:
    remaining = [float(x) for x in pb.buffers]
    assign: List[Tuple[int, ...]] = [tuple() for _ in range(pb.K + 1)]
    if precomputed_rates is None:
        rate_cache = {b: rates_for_beamset(pb, b) for b in set(beams)}
    else:
        rate_cache = precomputed_rates
    unscheduled = [r for r in range(1, pb.K + 1) if beams[pb.res_to_subband[r]]]
    while unscheduled:
        best_idx = -1
        best_key = -1e100
        best_users: Tuple[int, ...] = tuple()
        for idx, r in enumerate(unscheduled):
            t = pb.res_to_subband[r]
            rates = rate_cache[beams[t]]
            gain, users = choose_best_mode(pb, rates, remaining, strategy)
            if not users or gain <= 0.0:
                key = -1e90
            elif mode == 2:
                # Regret approximation: resources in smaller subbands are less replaceable.
                key = gain + 0.03 * gain / max(1, len(pb.subband_res[t]))
            else:
                key = gain
            if key > best_key + 1e-9:
                best_key = key
                best_idx = idx
                best_users = users
        if best_idx < 0 or not best_users:
            break
        r = unscheduled.pop(best_idx)
        t = pb.res_to_subband[r]
        rates = rate_cache[beams[t]]
        q = len(best_users)
        real_gain = 0.0
        for u in best_users:
            g = min(remaining[u], float(rates[u][q]))
            if g > 0:
                remaining[u] -= g
                real_gain += g
        if real_gain > 0:
            assign[r] = best_users
    sol = Solution(beams=[tuple(b) for b in beams], assign=assign)
    sol.score = score_solution(pb, sol)
    return sol


def estimate_candidate_value(pb: Problem, beamset: Tuple[int, ...], res_count: int, proxy_depth: int) -> float:
    if not beamset or res_count <= 0:
        return 0.0
    rates = rates_for_beamset(pb, beamset)
    remaining = [float(x) for x in pb.buffers]
    total = 0.0
    # Use at most two representative resources for fast candidate ranking.
    for _ in range(min(res_count, proxy_depth)):
        _, users = choose_best_mode(pb, rates, remaining, 0)
        if not users:
            break
        q = len(users)
        for u in users:
            g = min(remaining[u], float(rates[u][q]))
            remaining[u] -= g
            total += g
    return total


def precompute_candidate_values(
    pb: Problem,
    candidates: Sequence[Tuple[int, ...]],
    config: SolverConfig,
) -> Tuple[List[List[List[int]]], List[List[float]]]:
    """Precompute candidate rates and full-depth resource-count proxy values."""
    all_rates: List[List[List[int]]] = []
    proxy_values: List[List[float]] = []
    max_res_count = max([0] + [len(res_list) for res_list in pb.subband_res])
    for beamset in candidates:
        rates = rates_for_beamset(pb, beamset)
        all_rates.append(rates)
        remaining = [float(x) for x in pb.buffers]
        values = [0.0] * (max_res_count + 1)
        total = 0.0
        for res_count in range(1, max_res_count + 1):
            _, users = choose_best_mode(pb, rates, remaining, 0)
            if users:
                q = len(users)
                for u in users:
                    g = min(remaining[u], float(rates[u][q]))
                    remaining[u] -= g
                    total += g
            values[res_count] = total
        proxy_values.append(values)
    return all_rates, proxy_values


def candidate_proxy_from_rates(
    pb: Problem,
    rates: List[List[int]],
    res_count: int,
    depth: int,
    mode: int,
) -> float:
    if res_count <= 0:
        return 0.0
    remaining = [float(x) for x in pb.buffers]
    gains: List[float] = []
    for _ in range(min(res_count, max(1, depth))):
        _, users = choose_best_mode(pb, rates, remaining, 0)
        if not users:
            break
        q = len(users)
        step = 0.0
        for u in users:
            g = min(remaining[u], float(rates[u][q]))
            remaining[u] -= g
            step += g
        if step <= 0.0:
            break
        gains.append(step)
    if not gains:
        return 0.0
    total = sum(gains)
    if mode == 1:
        return total
    if mode == 2:
        return total * (float(res_count) / float(len(gains)))
    if mode == 3:
        tail = gains[-1]
        return total + tail * math.log1p(max(0, res_count - len(gains)))
    if mode == 4:
        last = gains[-1]
        extra = 0.0
        decay = 0.65
        for _ in range(max(0, res_count - len(gains))):
            last *= decay
            extra += last
        return total + extra
    return total


def dp_initial(pb: Problem, candidates: List[Tuple[int, ...]], values: List[List[float]]) -> List[Tuple[int, ...]]:
    budget = min(pb.beam_max, pb.T * pb.P)
    neg = -1e100
    dp = [[neg] * (budget + 1) for _ in range(pb.T + 1)]
    parent = [[-1] * (budget + 1) for _ in range(pb.T + 1)]
    dp[0][0] = 0.0
    costs = [len(c) for c in candidates]
    for t in range(pb.T):
        for b in range(budget + 1):
            base = dp[t][b]
            if base <= neg / 2:
                continue
            for ci, cost in enumerate(costs):
                nb = b + cost
                if nb <= budget:
                    val = base + values[t][ci]
                    if val > dp[t + 1][nb]:
                        dp[t + 1][nb] = val
                        parent[t + 1][nb] = ci
    best_b = max(range(budget + 1), key=lambda b: dp[pb.T][b])
    out: List[Tuple[int, ...]] = [tuple() for _ in range(pb.T)]
    b = best_b
    for t in range(pb.T, 0, -1):
        ci = parent[t][b]
        if ci < 0:
            ci = 0
        out[t - 1] = candidates[ci]
        b -= costs[ci]
    return out


def total_beam_count(beams: Sequence[Tuple[int, ...]]) -> int:
    return sum(len(b) for b in beams)


def solve_problem(
    pb: Problem,
    config: SolverConfig = DEFAULT_CONFIG,
    profile: Optional[SolverProfile] = None,
) -> Solution:
    start = time.perf_counter()
    deadline = start + config.soft_time_limit - config.safety_margin
    empty = make_empty_solution(pb)
    best = empty

    t0 = time.perf_counter()
    candidates = generate_candidates(pb, config)
    cand_index = {c: i for i, c in enumerate(candidates)}
    t1 = time.perf_counter()
    candidate_rates, candidate_proxy_values = precompute_candidate_values(pb, candidates, config)
    t2 = time.perf_counter()
    values: List[List[float]] = []
    full_depth_values: List[List[float]] = []
    for t in range(pb.T):
        rc = len(pb.subband_res[t])
        full_depth_values.append([candidate_proxy_values[ci][rc] for ci in range(len(candidates))])
        if config.proxy_mode == 0:
            shallow_rc = 1 if rc <= 1 or config.proxy_depth < 2 else 2
            values.append([candidate_proxy_values[ci][shallow_rc] for ci in range(len(candidates))])
        else:
            if config.proxy_mode == 1:
                depth = min(rc, 3)
            elif config.proxy_mode == 2:
                depth = min(rc, 4)
            elif config.proxy_mode == 3:
                depth = min(rc, int(math.ceil(math.sqrt(max(1, rc)))))
            else:
                depth = min(rc, int(math.ceil(math.log2(max(1, rc)) + 1.0)))
            extrap_mode = 1 if config.proxy_mode in (1, 2) else config.proxy_mode
            values.append(
                [
                    candidate_proxy_from_rates(pb, candidate_rates[ci], rc, depth, extrap_mode)
                    for ci in range(len(candidates))
                ]
            )

    starts: List[List[Tuple[int, ...]]] = [dp_initial(pb, candidates, values)]
    if config.add_full_depth_start:
        starts.append(dp_initial(pb, candidates, full_depth_values))
    if config.extra_global_start:
        best_global = max(candidates, key=lambda c: sum(values[t][cand_index[c]] for t in range(pb.T)))
        starts.append([best_global for _ in range(pb.T)])
    t3 = time.perf_counter()

    evals = 0
    seen_allocs = set()

    candidate_rate_cache = {candidates[i]: candidate_rates[i] for i in range(len(candidates))}

    def ensure_rates_for(beams: Sequence[Tuple[int, ...]]) -> None:
        for beamset in set(beams):
            if beamset not in candidate_rate_cache:
                candidate_rate_cache[beamset] = rates_for_beamset(pb, beamset)

    def evaluate(beams: List[Tuple[int, ...]]) -> Solution:
        nonlocal evals, best
        evals += 1
        ensure_rates_for(beams)
        # Keep evaluation very cheap for online time limits.
        plan0 = config.eval_plans[0]
        if config.use_global_schedule:
            best_local = schedule_resources_global(
                pb, beams, config.use_global_schedule, plan0[1], precomputed_rates=candidate_rate_cache
            )
        else:
            best_local = schedule_resources(pb, beams, plan0[0], plan0[1], precomputed_rates=candidate_rate_cache)
        for order_kind, strategy in config.eval_plans[1:]:
            if config.use_global_schedule:
                alt_local = schedule_resources_global(
                    pb, beams, config.use_global_schedule, strategy, precomputed_rates=candidate_rate_cache
                )
            else:
                alt_local = schedule_resources(pb, beams, order_kind, strategy, precomputed_rates=candidate_rate_cache)
            if alt_local.score > best_local.score:
                best_local = alt_local
        if config.assignment_refine_passes > 0:
            refined_local = refine_resource_assignments(
                pb,
                best_local,
                config.assignment_refine_passes,
                precomputed_rates=candidate_rate_cache,
                deadline=deadline,
            )
            if refined_local.score > best_local.score + 1e-9:
                best_local = refined_local
        ok, _ = validate_solution(pb, best_local)
        if not ok:
            best_local = empty
        if best_local.score > best.score + 1e-9:
            best = best_local
        return best_local

    current = starts[0]
    for beams in starts:
        key = tuple(beams)
        if key in seen_allocs:
            continue
        seen_allocs.add(key)
        sol = evaluate(beams)
        if sol.score >= best.score:
            current = beams
        if time.perf_counter() > deadline or evals >= config.max_evaluations:
            break

    if config.refine_single_subband and time.perf_counter() <= deadline and evals < config.max_evaluations:
        current_score_proxy = [values[t][cand_index.get(current[t], 0)] for t in range(pb.T)]
        remaining_budget = pb.beam_max - total_beam_count(current)
        trials: List[Tuple[float, int, Tuple[int, ...]]] = []
        for t in range(pb.T):
            old = current[t]
            old_cost = len(old)
            old_proxy = current_score_proxy[t]
            allowed = remaining_budget + old_cost
            for ci, cand in enumerate(candidates):
                if cand == old or len(cand) > allowed:
                    continue
                delta = values[t][ci] - old_proxy
                if delta > -1e-9:
                    trials.append((delta, t, cand))
        trials.sort(key=lambda x: (-x[0], -len(x[2]), x[1], x[2]))
        tried = 0
        for _, t, cand in trials:
            if tried >= config.refine_trials or evals >= config.max_evaluations or time.perf_counter() > deadline:
                break
            trial = list(current)
            trial[t] = cand
            if total_beam_count(trial) > pb.beam_max:
                continue
            key = tuple(trial)
            if key in seen_allocs:
                continue
            seen_allocs.add(key)
            tried += 1
            sol = evaluate(trial)
            if sol.score >= best.score:
                current = trial

    if config.refine_pair_subband and time.perf_counter() <= deadline and evals < config.max_evaluations:
        current_score_proxy = [values[t][cand_index.get(current[t], 0)] for t in range(pb.T)]
        costs = [len(c) for c in candidates]
        trials2: List[Tuple[float, int, Tuple[int, ...], int, Tuple[int, ...]]] = []
        current_budget = total_beam_count(current)
        top_by_subband: List[List[Tuple[float, Tuple[int, ...], int]]] = []
        for t in range(pb.T):
            opts: List[Tuple[float, Tuple[int, ...], int]] = []
            old = current[t]
            old_proxy = current_score_proxy[t]
            for ci, cand in enumerate(candidates):
                if cand == old:
                    continue
                opts.append((values[t][ci] - old_proxy, cand, costs[ci]))
            opts.sort(key=lambda x: (-x[0], abs(x[2] - len(old)), x[1]))
            top_by_subband.append(opts[:4])
        for a in range(pb.T):
            old_a_cost = len(current[a])
            for da, cand_a, cost_a in top_by_subband[a]:
                freed = old_a_cost - cost_a
                if freed < 0:
                    continue
                for b in range(pb.T):
                    if b == a:
                        continue
                    old_b_cost = len(current[b])
                    for db, cand_b, cost_b in top_by_subband[b]:
                        new_budget = current_budget - old_a_cost - old_b_cost + cost_a + cost_b
                        if new_budget <= pb.beam_max and cost_b - old_b_cost <= freed + 2:
                            trials2.append((da + db, a, cand_a, b, cand_b))
        trials2.sort(key=lambda x: (-x[0], x[1], x[3], x[2], x[4]))
        tried = 0
        for _, a, cand_a, b, cand_b in trials2:
            if tried >= config.pair_refine_trials or evals >= config.max_evaluations or time.perf_counter() > deadline:
                break
            trial = list(current)
            trial[a] = cand_a
            trial[b] = cand_b
            if total_beam_count(trial) > pb.beam_max:
                continue
            key = tuple(trial)
            if key in seen_allocs:
                continue
            seen_allocs.add(key)
            tried += 1
            sol = evaluate(trial)
            if sol.score >= best.score:
                current = trial

    if config.ultra_safe_swap and time.perf_counter() <= deadline:
        base_beams = list(best.beams)
        base_budget = total_beam_count(base_beams)
        base_proxy = [values[t][cand_index.get(base_beams[t], 0)] for t in range(pb.T)]
        swap_trials: List[Tuple[float, int, Tuple[int, ...]]] = []
        for t in range(pb.T):
            old = base_beams[t]
            old_cost = len(old)
            if old_cost == 0:
                continue
            for ci, cand in enumerate(candidates):
                if cand == old or len(cand) != old_cost:
                    continue
                delta = values[t][ci] - base_proxy[t]
                if delta >= -1e-9:
                    swap_trials.append((delta, t, cand))
        swap_trials.sort(key=lambda x: (-x[0], x[1], x[2]))
        tried = 0
        for _, t, cand in swap_trials:
            if tried >= config.ultra_safe_trials or time.perf_counter() > deadline:
                break
            trial = list(base_beams)
            trial[t] = cand
            if total_beam_count(trial) != base_budget or total_beam_count(trial) > pb.beam_max:
                continue
            key = tuple(trial)
            if key in seen_allocs:
                continue
            seen_allocs.add(key)
            tried += 1
            evals += 1
            order_kind, strategy = config.eval_plans[0]
            if config.use_global_schedule:
                sol = schedule_resources_global(
                    pb, trial, config.use_global_schedule, strategy, precomputed_rates=candidate_rate_cache
                )
            else:
                sol = schedule_resources(pb, trial, order_kind, strategy, precomputed_rates=candidate_rate_cache)
            if config.assignment_refine_passes > 0:
                refined_sol = refine_resource_assignments(
                    pb,
                    sol,
                    config.assignment_refine_passes,
                    precomputed_rates=candidate_rate_cache,
                    deadline=deadline,
                )
                if refined_sol.score > sol.score + 1e-9:
                    sol = refined_sol
            ok, _ = validate_solution(pb, sol)
            if ok and sol.score > best.score + 1e-9:
                best = sol
                base_beams = trial
                base_budget = total_beam_count(base_beams)
                base_proxy = [values[tt][cand_index.get(base_beams[tt], 0)] for tt in range(pb.T)]

    if config.beam_mutation_search and time.perf_counter() <= deadline:
        beam_scores = [0.0] * pb.P
        for u in range(pb.N):
            w = max(1.0, float(pb.buffers[u])) * (1.0 + max(-20.0, min(30.0, pb.sinr[u])) / 30.0)
            for b, c in enumerate(pb.cap[u]):
                beam_scores[b] += w * c
        beam_order = sorted(range(pb.P), key=lambda b: (-beam_scores[b], b))[: max(1, config.mutation_top_beams)]
        proxy_cache: Dict[Tuple[int, Tuple[int, ...]], float] = {}

        def local_beam_proxy(t: int, beamset: Tuple[int, ...]) -> float:
            key = (t, beamset)
            cached = proxy_cache.get(key)
            if cached is not None:
                return cached
            if not beamset:
                proxy_cache[key] = 0.0
                return 0.0
            ensure_rates_for([beamset])
            rc = len(pb.subband_res[t])
            depth = min(rc, max(1, config.proxy_depth))
            val = candidate_proxy_from_rates(pb, candidate_rate_cache[beamset], rc, depth, 1)
            proxy_cache[key] = val
            return val

        base_beams = list(best.beams)
        base_budget = total_beam_count(base_beams)
        mutation_trials: List[Tuple[float, int, Tuple[int, ...], Tuple[int, ...]]] = []
        for t in range(pb.T):
            old = base_beams[t]
            old_set = set(old)
            old_proxy = local_beam_proxy(t, old)
            if base_budget < pb.beam_max and len(old) < pb.P:
                for b in beam_order:
                    if b in old_set:
                        continue
                    new = tuple(sorted(old_set | {b}))
                    delta = local_beam_proxy(t, new) - old_proxy
                    mutation_trials.append((delta, t, old, new))
            if old:
                drop_order = sorted(old, key=lambda b: (beam_scores[b], b))[: min(3, len(old))]
                for b in beam_order:
                    if b in old_set:
                        continue
                    for drop in drop_order:
                        new_set = set(old_set)
                        new_set.remove(drop)
                        new_set.add(b)
                        new = tuple(sorted(new_set))
                        if new == old:
                            continue
                        delta = local_beam_proxy(t, new) - old_proxy
                        mutation_trials.append((delta, t, old, new))

        mutation_trials.sort(key=lambda x: (-x[0], x[1], x[3]))
        tried = 0
        for _, t, old, new in mutation_trials:
            if tried >= config.beam_mutation_trials or time.perf_counter() > deadline:
                break
            if base_beams[t] != old:
                continue
            trial = list(base_beams)
            trial[t] = new
            if total_beam_count(trial) > pb.beam_max:
                continue
            key = tuple(trial)
            if key in seen_allocs:
                continue
            seen_allocs.add(key)
            tried += 1
            sol = evaluate(trial)
            if sol.score > best.score + 1e-9:
                best = sol
                base_beams = list(best.beams)
                base_budget = total_beam_count(base_beams)

    ok, _ = validate_solution(pb, best)
    if not ok:
        best = empty
    best.score = score_solution(pb, best)
    if profile is not None:
        profile.candidate_count = len(candidates)
        profile.evaluation_count = evals
        profile.final_score = best.score
        profile.valid = True
        profile.stage_times = {
            "candidate_generation_sec": t1 - t0,
            "candidate_valuation_sec": t2 - t1,
            "dp_start_sec": t3 - t2,
            "search_total_sec": time.perf_counter() - t3,
            "total_sec": time.perf_counter() - start,
        }
    return best


def solve_io(data: str, config: SolverConfig = BEST_CONFIG) -> str:
    pb = parse_problem(data)
    empty = make_empty_solution(pb)
    profile = SolverProfile() if PROFILE_TO_STDERR else None
    try:
        sol = solve_problem(pb, config=config, profile=profile)
        ok, _ = validate_solution(pb, sol)
        if not ok:
            sol = empty
    except Exception:
        sol = empty
    if profile is not None:
        print(
            {
                "candidate_count": profile.candidate_count,
                "evaluation_count": profile.evaluation_count,
                "final_score": profile.final_score,
                "stage_times": profile.stage_times,
            },
            file=sys.stderr,
        )
    return solution_to_output(pb, sol)


def main() -> None:
    data = sys.stdin.read()
    if not data.strip():
        return
    sys.stdout.write(solve_io(data))


if __name__ == "__main__":
    main()
