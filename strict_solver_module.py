from __future__ import annotations

from typing import Dict, Any, List, Tuple, Set

from data_module import load_instance, ModelParams
from functions_module import speed_time_dependent


def _require_gurobi():
    try:
        import gurobipy as gp  # type: ignore
        from gurobipy import GRB  # type: ignore
        return gp, GRB
    except Exception as e:  # pragma: no cover
        raise RuntimeError("严格模型依赖 gurobipy。请先安装并配置 Gurobi。") from e


def _ordered_route_from_arcs(arcs: List[Tuple[int, int]], depots: Set[int]) -> Tuple[List[int], bool]:
    if not arcs:
        return [], True

    out_next: Dict[int, int] = {}
    in_deg: Dict[int, int] = {}
    out_deg: Dict[int, int] = {}
    for i, j in arcs:
        out_next[i] = j
        out_deg[i] = out_deg.get(i, 0) + 1
        in_deg[j] = in_deg.get(j, 0) + 1

    starts = [n for n, od in out_deg.items() if od > 0 and in_deg.get(n, 0) == 0]
    if starts:
        cur = starts[0]
    else:
        depot_starts = [i for i, _ in arcs if i in depots]
        cur = depot_starts[0] if depot_starts else arcs[0][0]

    route = [cur]
    visited_nodes = {cur}
    valid = True
    while cur in out_next:
        nxt = out_next[cur]
        route.append(nxt)
        if nxt in visited_nodes and nxt not in depots:
            valid = False
            break
        visited_nodes.add(nxt)
        cur = nxt
        if cur in depots and len(route) > 1:
            break

    used_arcs = {(route[i], route[i + 1]) for i in range(len(route) - 1)}
    if len(used_arcs) < len(arcs):
        valid = False
    return route, valid


def solve_instance_strict(
    coord_csv_path: str,
    info_txt_path: str,
    n_customers_sample: int = 20,
    n_vehicles: int = 4,
    n_trips: int = 3,
    seed: int = 42,
    time_limit_sec: int = 180,
    mip_gap: float = 0.02,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    文档3.2.5最终精修版：按约束编号组织。
    保持文档参数：B_u=0.27。
    """
    gp, GRB = _require_gurobi()

    if verbose:
        print("[STRICT] 开始构建严格模型（文档3.2.5）...")

    params = ModelParams(B_u=0.27)
    ins = load_instance(
        coord_csv_path=coord_csv_path,
        info_txt_path=info_txt_path,
        params=params,
        n_customers_sample=n_customers_sample,
        n_vehicles=n_vehicles,
        n_trips=n_trips,
        seed=seed,
    )

    V = list(ins.all_nodes().keys())
    D = list(ins.depots.keys())
    C = list(ins.customers.keys())
    Ch = list(ins.hard_customers)
    Cs = list(ins.soft_customers)
    Co = list(ins.open_customers)
    K = list(ins.K)
    R = list(ins.R)

    p = ins.params
    M = p.M

    m = gp.Model("strict_model_3_2_5")
    m.Params.TimeLimit = time_limit_sec
    m.Params.MIPGap = mip_gap
    m.Params.OutputFlag = 1 if verbose else 0

    # 优先尽快找到可行整数解（40客户等中大规模更稳）
    m.Params.MIPFocus = 1
    m.Params.Heuristics = 0.3
    m.Params.NoRelHeurTime = min(120, max(30, int(time_limit_sec * 0.1)))

    if verbose:
        print(f"[STRICT] 数据规模: |V|={len(V)}, |C|={len(C)}, |K|={len(K)}, |R|={len(R)}")
        print(f"[STRICT] 参数: B_u={p.B_u}, time_limit={time_limit_sec}s, mip_gap={mip_gap}")

    # -------------------------
    # 决策变量 (3.65)-(3.70)
    # -------------------------
    xk = m.addVars(V, V, K, vtype=GRB.BINARY, name="xk")            # (3.65)
    xu = m.addVars(V, V, K, R, vtype=GRB.BINARY, name="xu")         # (3.66)
    yk = m.addVars(C, K, vtype=GRB.BINARY, name="yk")               # (3.67)
    yu = m.addVars(C, K, R, vtype=GRB.BINARY, name="yu")            # (3.68)
    zp = m.addVars(V, K, R, vtype=GRB.BINARY, name="zp")            # (3.69)
    zn = m.addVars(V, K, R, vtype=GRB.BINARY, name="zn")            # (3.70)

    # 中间变量
    T = m.addVars(C, lb=p.T0, ub=p.T1, vtype=GRB.CONTINUOUS, name="T")
    Tak_a = m.addVars(V, K, lb=p.T0, ub=p.T1, vtype=GRB.CONTINUOUS, name="Tak_a")
    Tak_d = m.addVars(V, K, lb=p.T0, ub=p.T1 + 3, vtype=GRB.CONTINUOUS, name="Tak_d")
    Tau_a = m.addVars(V, K, R, lb=p.T0, ub=p.T1, vtype=GRB.CONTINUOUS, name="Tau_a")
    Tau_d = m.addVars(V, K, R, lb=p.T0, ub=p.T1 + 3, vtype=GRB.CONTINUOUS, name="Tau_d")

    Qk = m.addVars(V, K, lb=0.0, ub=p.Q_k, vtype=GRB.CONTINUOUS, name="Qk")
    Qu = m.addVars(V, K, R, lb=0.0, ub=p.Q_u, vtype=GRB.CONTINUOUS, name="Qu")
    bk = m.addVars(V, K, lb=0.0, ub=p.B_k, vtype=GRB.CONTINUOUS, name="bk")
    bu = m.addVars(V, K, R, lb=0.0, ub=p.B_u, vtype=GRB.CONTINUOUS, name="bu")

    P = m.addVars(C, lb=0.0, vtype=GRB.CONTINUOUS, name="P")
    U = m.addVars(C, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="U")

    # max线性化辅助变量：
    wait_k = m.addVars(C, K, lb=0.0, vtype=GRB.CONTINUOUS, name="wait_k")      # max(0, EET_i - Tak_a)
    m59 = m.addVars(C, K, R, lb=p.T0, ub=p.T1 + 3, vtype=GRB.CONTINUOUS, name="m59")  # max(Tak_a+t_s, Tau_a)
    hover = m.addVars(V, V, K, R, lb=0.0, vtype=GRB.CONTINUOUS, name="hover")

    # 软窗分段：
    lam1 = m.addVars(Cs, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="lam1")
    lam2 = m.addVars(Cs, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="lam2")
    lam3 = m.addVars(Cs, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="lam3")
    lam4 = m.addVars(Cs, lb=0.0, ub=1.0, vtype=GRB.CONTINUOUS, name="lam4")
    b12 = m.addVars(Cs, vtype=GRB.BINARY, name="b12")
    b23 = m.addVars(Cs, vtype=GRB.BINARY, name="b23")
    b34 = m.addVars(Cs, vtype=GRB.BINARY, name="b34")

    # 能耗常量
    veh_e = {(i, j): max(0.0, p.veh_energy_alpha * ins.wl_ij[(i, j)]) for i in V for j in V}
    drn_fly = {(i, j): (2 * p.e1 + p.e2 * (ins.l_ij[(i, j)] / max(1e-9, p.v_u))) for i in V for j in V}

    if verbose:
        print("[STRICT] 创建变量完成，开始添加约束...")

    # 去自环
    for i in V:
        for k in K:
            m.addConstr(xk[i, i, k] == 0)
            for r in R:
                m.addConstr(xu[i, i, k, r] == 0)

    # -------------------------
    # 路径约束 (3.11)-(3.23)
    # -------------------------
    for d in D:
        out_d = gp.quicksum(xk[d, j, k] for j in C for k in K)
        in_d = gp.quicksum(xk[j, d, k] for j in C for k in K)
        m.addConstr(out_d == in_d)  # (3.11)

        # 业务增强约束：每个配送中心都必须被启用
        m.addConstr(out_d >= 1, name=f"depot_{d}_must_be_used_out")
        m.addConstr(in_d >= 1, name=f"depot_{d}_must_be_used_in")

    for j in C:
        for k in K:
            m.addConstr(gp.quicksum(xk[i, j, k] for i in V if i != j) == gp.quicksum(xk[j, h, k] for h in V if h != j))  # (3.12)
            m.addConstr(gp.quicksum(xk[i, j, k] for i in V if i != j) == yk[j, k])  # (3.13)

    for j in C:
        for k in K:
            for r in R:
                m.addConstr(gp.quicksum(xu[i, j, k, r] for i in V if i != j) <= 1)  # (3.14)
                m.addConstr(gp.quicksum(xu[i, j, k, r] for i in V if i != j) == gp.quicksum(xu[j, h, k, r] for h in V if h != j))  # (3.18)

    for i in C:
        for k in K:
            m.addConstr(gp.quicksum(zp[i, k, r] for r in R) <= gp.quicksum(xk[i, j, k] for j in V if j != i))  # (3.16)
            m.addConstr(gp.quicksum(zn[i, k, r] for r in R) <= gp.quicksum(xk[i, j, k] for j in V if j != i))  # (3.17)

    for i in C:
        for k in K:
            for r in R:
                m.addConstr(zp[i, k, r] + zn[i, k, r] <= 1)  # (3.19)

    for i in C:
        m.addConstr(gp.quicksum(yk[i, k] for k in K) + gp.quicksum(yu[i, k, r] for k in K for r in R) == 1)  # (3.21)

    # 补充严格语义：每车至多一个起始仓与一个返回仓
    use_k = m.addVars(K, vtype=GRB.BINARY, name="use_k")
    for k in K:
        m.addConstr(gp.quicksum(xk[d, j, k] for d in D for j in C) <= use_k[k])
        m.addConstr(gp.quicksum(xk[i, d, k] for d in D for i in C) <= use_k[k])

    # 车辆子环消除（MTZ）
    ord_k = m.addVars(C, K, lb=0.0, ub=len(C), vtype=GRB.CONTINUOUS, name="ord_k")
    for k in K:
        for i in C:
            for j in C:
                if i == j:
                    continue
                m.addConstr(ord_k[j, k] >= ord_k[i, k] + 1 - len(C) * (1 - xk[i, j, k]))

    # 无人机子环消除（按每车每行程）
    ord_u = m.addVars(C, K, R, lb=0.0, ub=len(C), vtype=GRB.CONTINUOUS, name="ord_u")
    for k in K:
        for r in R:
            for i in C:
                for j in C:
                    if i == j:
                        continue
                    m.addConstr(ord_u[j, k, r] >= ord_u[i, k, r] + 1 - len(C) * (1 - xu[i, j, k, r]))

    # -------------------------
    # 载重约束 (3.24)-(3.35)
    # -------------------------
    for k in K:
        m.addConstr(
            gp.quicksum(ins.customers[i].demand * yk[i, k] for i in C)
            + gp.quicksum(ins.customers[i].demand * yu[i, k, r] for i in C for r in R)
            <= p.Q_k
        )  # (3.24)

        for r in R:
            m.addConstr(gp.quicksum(ins.customers[i].demand * yu[i, k, r] for i in C) <= p.Q_u)  # (3.25)

    for i in V:
        for k in K:
            for r in R:
                load_r = gp.quicksum(ins.customers[j].demand * yu[j, k, r] for j in C)
                m.addConstr(Qu[i, k, r] >= load_r - M * (1 - zp[i, k, r]))  # (3.30)
                m.addConstr(Qu[i, k, r] <= load_r + M * (1 - zp[i, k, r]))  # (3.31)

    for i in V:
        for j in C:
            dj = ins.customers[j].demand
            for k in K:
                for r in R:
                    m.addConstr(Qu[j, k, r] >= Qu[i, k, r] - dj - M * (2 - xu[i, j, k, r] - yu[j, k, r]))  # (3.32)
                    m.addConstr(Qu[j, k, r] <= Qu[i, k, r] - dj + M * (2 - xu[i, j, k, r] - yu[j, k, r]))  # (3.33补全)

    for i in C:
        for j in C:
            if i == j:
                continue
            dj = ins.customers[j].demand
            for k in K:
                for r in R:
                    m.addConstr(Qu[j, k, r] >= Qu[i, k, r] - dj - M * (3 - xu[i, j, k, r] - yu[i, k, r] - yu[j, k, r]))  # (3.34)
                    m.addConstr(Qu[j, k, r] <= Qu[i, k, r] - dj + M * (3 - xu[i, j, k, r] - yu[i, k, r] - yu[j, k, r]))  # (3.35)

    # -------------------------
    # 能耗约束 (3.36)-(3.46)
    # -------------------------
    for d in D:
        for j in C:
            for k in K:
                m.addConstr(bk[d, k] >= p.B_k - M * (1 - xk[d, j, k]))  # (3.36)
                m.addConstr(bk[d, k] <= p.B_k + M * (1 - xk[d, j, k]))  # (3.37)

    for i in V:
        for j in C:
            for k in K:
                e = veh_e[i, j]
                m.addConstr(bk[j, k] >= bk[i, k] - e - M * (2 - xk[i, j, k] - yk[j, k]))  # (3.38)
                m.addConstr(bk[j, k] <= bk[i, k] - e + M * (2 - xk[i, j, k] - yk[j, k]))  # (3.39)

    for k in K:
        m.addConstr(gp.quicksum(veh_e[i, j] * xk[i, j, k] for i in V for j in V if i != j) <= p.B_k * (1 - p.eps_k))  # (3.40)
        for i in V:
            for j in V:
                if i != j:
                    m.addConstr(bk[i, k] >= (veh_e[i, j] + p.B_k * p.eps_k) * xk[i, j, k])  # (3.41)

    for i in V:
        for k in K:
            for r in R:
                m.addConstr(bu[i, k, r] >= p.B_u - M * (1 - zp[i, k, r]))  # (3.42)
                m.addConstr(bu[i, k, r] <= p.B_u + M * (1 - zp[i, k, r]))  # (3.43)

    for i in V:
        for j in V:
            if i == j:
                continue
            for k in K:
                for r in R:
                    ef = drn_fly[i, j]
                    m.addConstr(hover[i, j, k, r] >= Tak_a[j, k] + p.t1 - Tau_a[j, k, r] - M * (1 - xu[i, j, k, r]))
                    m.addConstr(hover[i, j, k, r] <= M * xu[i, j, k, r])


    for k in K:
        for r in R:
            m.addConstr(
                p.B_u
                - gp.quicksum(drn_fly[g, h] * xu[g, h, k, r] for g in V for h in V if g != h)
                - p.e3 * gp.quicksum(hover[g, h, k, r] for g in V for h in V if g != h)
                >= p.B_u * p.eps_u
            )  # (3.46)

    # -------------------------
    # 时间约束 (3.47)-(3.64)
    # -------------------------
    for d in D:
        for k in K:
            m.addConstr(Tak_d[d, k] >= p.T0)  # (3.47)
            m.addConstr(Tak_a[d, k] <= p.T1)  # (3.48)

            for r in R:
                m.addConstr(Tau_d[d, k, r] >= p.T0)  # (3.53)
                m.addConstr(Tau_a[d, k, r] <= p.T1)  # (3.54)

    for i in V:
        for j in V:
            if i == j:
                continue
            tij = ins.wl_ij[(i, j)] / max(1e-9, speed_time_dependent((p.T0 + p.T1) / 2.0))
            for k in K:
                m.addConstr(Tak_a[j, k] >= Tak_d[i, k] + tij - M * (1 - xk[i, j, k]))  # (3.49)
                m.addConstr(Tak_a[j, k] <= Tak_d[i, k] + tij + M * (1 - xk[i, j, k]))  # (3.50)
                for r in R:
                    tu = ins.l_ij[(i, j)] / max(1e-9, p.v_u) + p.t1
                    m.addConstr(Tau_a[j, k, r] >= Tau_d[i, k, r] + tu - M * (1 - xu[i, j, k, r]))  # (3.55)
                    m.addConstr(Tau_a[j, k, r] <= Tau_d[i, k, r] + tu + M * (1 - xu[i, j, k, r]))  # (3.56)

    for i in C:
        node = ins.customers[i]
        for k in K:
            if node.eet is not None:
                m.addConstr(wait_k[i, k] >= node.eet - Tak_a[i, k])
            m.addConstr(wait_k[i, k] >= 0.0)

            for r in R:
                m.addConstr(Tau_d[i, k, r] >= Tak_d[i, k] - M * (1 - zp[i, k, r]))  # (3.62)

        for k in K:
            m.addConstr(T[i] >= Tak_a[i, k] - M * (1 - yk[i, k]))
            m.addConstr(T[i] <= Tak_a[i, k] + M * (1 - yk[i, k]))
            for r in R:
                m.addConstr(T[i] >= Tau_a[i, k, r] - M * (1 - yu[i, k, r]))
                m.addConstr(T[i] <= Tau_a[i, k, r] + M * (1 - yu[i, k, r]))

    for i in Ch:
        n = ins.customers[i]
        m.addConstr(T[i] >= n.eet)  # (3.61)
        m.addConstr(T[i] <= n.elt)  # (3.61)

    # -------------------------
    # 满意度与惩罚 (3.1)-(3.4)
    # -------------------------
    for i in Ch:
        n = ins.customers[i]
        early = m.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name=f"hard_early_{i}")
        m.addConstr(early >= n.eet - T[i])
        m.addConstr(U[i] == 1.0)
        m.addConstr(P[i] == p.c_1 * early)

    for i in Co:
        m.addConstr(U[i] == 1.0)
        m.addConstr(P[i] == 0.0)

    # 软窗：四段凸组合 + 邻接二进制（最终精修）
    for i in Cs:
        n = ins.customers[i]
        eet, et, lt, elt = n.eet, n.et, n.lt, n.elt

        # 段权重
        m.addConstr(lam1[i] + lam2[i] + lam3[i] + lam4[i] == 1.0)
        m.addConstr(lam1[i] + lam2[i] <= b12[i])
        m.addConstr(lam2[i] + lam3[i] <= b23[i])
        m.addConstr(lam3[i] + lam4[i] <= b34[i])
        m.addConstr(b12[i] + b23[i] + b34[i] >= 1)

        # T_i 由四个端点凸组合（EET, ET, LT, ELT）
        m.addConstr(T[i] == eet * lam1[i] + et * lam2[i] + lt * lam3[i] + elt * lam4[i])

        # U_i 分段（0,1,1,0）
        m.addConstr(U[i] == 0.0 * lam1[i] + 1.0 * lam2[i] + 1.0 * lam3[i] + 0.0 * lam4[i])

        # P_i 分段（按式3.4端点值）
        p1 = p.c_2 * (et - eet)
        p2 = 0.0
        p3 = 0.0
        p4 = p.c_3 * (elt - lt)
        m.addConstr(P[i] == p1 * lam1[i] + p2 * lam2[i] + p3 * lam3[i] + p4 * lam4[i])

        m.addConstr(T[i] >= eet)
        m.addConstr(T[i] <= elt)

    # -------------------------
    # 双目标（epsilon-constraint）
    # -------------------------
    if verbose:
        print("[STRICT] 约束添加完成，开始第一阶段求解 MaxU...")

    maxU = gp.quicksum(U[i] for i in C)
    m.setObjective(maxU, GRB.MAXIMIZE)
    m.optimize()

    if m.SolCount == 0:
        msg = "严格模型在时限内未找到可行解（MaxU阶段）" if m.Status == GRB.TIME_LIMIT else "严格模型无可行解（MaxU阶段）"
        if verbose:
            print(f"[STRICT] MaxU阶段未得到可行解，状态码={m.Status}")
        return {
            "feasible": False,
            "status": str(m.Status),
            "message": msg,
            "meta": {"model": "strict_3_2_5_final", "B_u": p.B_u},
        }

    U_star = float(m.ObjVal)
    if verbose:
        print(f"[STRICT] MaxU阶段完成，U*={U_star:.6f}，开始第二阶段 MinC...")

    # min{sum xu,1} 线性化（每车一机）
    use_u = m.addVars(K, vtype=GRB.BINARY, name="use_u")
    for k in K:
        m.addConstr(gp.quicksum(xu[i, j, k, r] for i in V for j in V for r in R if i != j) <= M * use_u[k])

    fixed_vehicle = p.c_k * gp.quicksum(xk[d, j, k] for d in D for j in C for k in K)
    fixed_drone = p.c_u * gp.quicksum(use_u[k] for k in K)
    veh_cost = p.c_0 * gp.quicksum(veh_e[i, j] * xk[i, j, k] for i in V for j in V for k in K if i != j)
    drn_cost = p.c_0 * gp.quicksum(drn_fly[i, j] * xu[i, j, k, r] for i in V for j in V for k in K for r in R if i != j)
    hover_cost = p.c_0 * p.e3 * gp.quicksum(hover[i, j, k, r] for i in V for j in V for k in K for r in R if i != j)
    pen_cost = gp.quicksum(P[i] for i in C)

    m.addConstr(maxU >= 0.95 * U_star)
    m.setObjective(fixed_vehicle + fixed_drone + veh_cost + drn_cost + hover_cost + pen_cost, GRB.MINIMIZE)
    m.optimize()

    if verbose:
        print(f"[STRICT] MinC阶段求解结束，状态码={m.Status}，解数={m.SolCount}")

    if m.SolCount == 0:
        msg = "严格模型在时限内未找到可行解（MinC阶段）" if m.Status == GRB.TIME_LIMIT else "严格模型无可行解（MinC阶段）"
        if verbose:
            print(f"[STRICT] MinC阶段未得到可行解，状态码={m.Status}")
        return {
            "feasible": False,
            "status": str(m.Status),
            "message": msg,
            "meta": {"model": "strict_3_2_5_final", "B_u": p.B_u, "U_star": U_star},
        }

    # 提取结果（有序路径 + 连通性诊断）
    vehicle_paths: Dict[str, List[int]] = {}
    vehicle_arcs_raw: Dict[str, List[List[int]]] = {}
    broken_routes: Dict[str, bool] = {}

    for k in K:
        arcs_t = [(i, j) for i in V for j in V if i != j and xk[i, j, k].X > 0.5]
        if arcs_t:
            route, ok = _ordered_route_from_arcs(arcs_t, set(D))
            vehicle_paths[str(k)] = route
            vehicle_arcs_raw[str(k)] = [[i, j] for i, j in arcs_t]
            broken_routes[str(k)] = (not ok)

    drone_paths: Dict[str, List[int]] = {}
    drone_arcs_raw: Dict[str, List[List[int]]] = {}
    broken_drone_routes: Dict[str, bool] = {}

    for k in K:
        for r in R:
            arcs_t = [(i, j) for i in V for j in V if i != j and xu[i, j, k, r].X > 0.5]
            if arcs_t:
                route, ok = _ordered_route_from_arcs(arcs_t, set(D))
                key = f"veh{k}_trip{r}"
                drone_paths[key] = route
                drone_arcs_raw[key] = [[i, j] for i, j in arcs_t]
                broken_drone_routes[key] = (not ok)

    penalties = {str(i): round(P[i].X, 6) for i in C}
    utilities = {str(i): round(U[i].X, 6) for i in C}

    if verbose:
        print(f"[STRICT] 严格模型求解成功：MinC={float(m.ObjVal):.6f}, MaxU={sum(U[i].X for i in C):.6f}")

    return {
        "feasible": True,
        "status": str(m.Status),
        "objective_cost": round(float(m.ObjVal), 6),
        "objective_utility": round(sum(U[i].X for i in C), 6),
        "vehicle_paths": vehicle_paths,
        "vehicle_arcs_raw": vehicle_arcs_raw,
        "route_diagnostics": {
            "broken_vehicle_routes": broken_routes,
            "broken_drone_routes": broken_drone_routes,
        },
        "drone_paths": drone_paths,
        "drone_arcs_raw": drone_arcs_raw,
        "service_times": {str(i): round(T[i].X, 6) for i in C},
        "penalties": penalties,
        "utilities": utilities,
        "meta": {
            "model": "strict_3_2_5_final",
            "B_u": p.B_u,
            "n_customers": len(C),
            "n_vehicles": len(K),
            "n_trips": len(R),
            "U_star": round(U_star, 6),
            "mip_gap": mip_gap,
            "time_limit_sec": time_limit_sec,
        },
    }
