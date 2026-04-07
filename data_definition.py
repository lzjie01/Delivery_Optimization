"""数据定义模块
对应文档：3.2.2 符号说明（集合/参数/变量基础）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple
import math
import random

import pandas as pd


@dataclass
class Node:
    nid: int
    x: float
    y: float
    node_type: str  # depot/hard/soft/open
    eet: float | None = None
    et: float | None = None
    lt: float | None = None
    elt: float | None = None
    demand: float = 0.0


@dataclass
class ProblemData:
    # 集合
    D: List[int] = field(default_factory=list)
    C: List[int] = field(default_factory=list)
    C_h: List[int] = field(default_factory=list)
    C_s: List[int] = field(default_factory=list)
    C_o: List[int] = field(default_factory=list)
    K: List[int] = field(default_factory=list)
    U: List[int] = field(default_factory=list)
    R: List[int] = field(default_factory=list)

    # 参数（表3.1）
    T0: float = 8.0
    T1: float = 18.0
    w_detour: float = 1.2
    c_k: float = 300.0
    c_u: float = 3.0
    c0: float = 1.0
    c1: float = 4.0
    c2: float = 2.0
    c3: float = 3.0
    e1: float = 0.005
    e2: float = 0.8
    e3: float = 0.5
    Q_k: float = 1000.0
    Q_u: float = 5.0
    B_k: float = 86.0
    B_u: float = 0.27
    eps_k: float = 0.2
    eps_u: float = 0.2
    v_u: float = 80.0
    t_s: float = 1.0 / 30.0
    t1: float = 1.0 / 120.0
    t2: float = 1.0 / 60.0
    M: float = 1e5

    # 节点与距离
    nodes: Dict[int, Node] = field(default_factory=dict)
    l_ij: Dict[Tuple[int, int], float] = field(default_factory=dict)   # 无人机欧氏距离
    wl_ij: Dict[Tuple[int, int], float] = field(default_factory=dict)  # 电动车绕行距离


def _parse_depots(info_path: Path) -> List[Tuple[float, float]]:
    lines = [ln.strip() for ln in info_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    depots: List[Tuple[float, float]] = []
    in_depot = False
    for ln in lines:
        if ln.startswith("DEPOTS"):
            in_depot = True
            continue
        if in_depot:
            if ln.startswith("id"):
                continue
            if "," in ln:
                parts = ln.split(",")
                if len(parts) >= 3 and parts[1] and parts[2]:
                    depots.append((float(parts[1]), float(parts[2])))
    return depots


def build_problem(
    coord_csv: str,
    info_txt: str,
    n_customers: int = 30,
    n_vehicles: int = 2,
    trips_per_drone: int = 4,
    seed: int = 42,
) -> ProblemData:
    random.seed(seed)
    data = ProblemData()

    df = pd.read_csv(coord_csv)
    depots_xy = _parse_depots(Path(info_txt))

    # 创建配送中心节点
    next_id = 0
    for x, y in depots_xy:
        data.nodes[next_id] = Node(nid=next_id, x=x, y=y, node_type="depot")
        data.D.append(next_id)
        next_id += 1

    # 仅截取小规模客户用于示例验证
    cdf = df.head(n_customers).copy()

    for _, row in cdf.iterrows():
        nid = int(row["id"]) + 1000  # 避免与配送中心冲突
        eet = row.get("EET", None)
        et = row.get("ET", None)
        lt = row.get("LT", None)
        elt = row.get("ELT", None)

        def _nan_to_none(v):
            return None if pd.isna(v) else float(v)

        eet = _nan_to_none(eet)
        et = _nan_to_none(et)
        lt = _nan_to_none(lt)
        elt = _nan_to_none(elt)

        # 类型划分：
        # 1) 仅 ET/LT：硬时间窗（将 EET=ET, ELT=LT）
        # 2) EET/ET/LT/ELT 全部存在：软时间窗
        # 3) 全部缺失：开放时间窗
        if eet is None and et is not None and lt is not None and elt is None:
            node_type = "hard"
            eet = et
            elt = lt
        elif eet is not None and et is not None and lt is not None and elt is not None:
            node_type = "soft"
        else:
            node_type = "open"

        demand = random.uniform(1.0, 20.0)
        data.nodes[nid] = Node(
            nid=nid,
            x=float(row["x-coord"]),
            y=float(row["y-coord"]),
            node_type=node_type,
            eet=eet,
            et=et,
            lt=lt,
            elt=elt,
            demand=demand,
        )
        data.C.append(nid)
        if node_type == "hard":
            data.C_h.append(nid)
        elif node_type == "soft":
            data.C_s.append(nid)
        else:
            data.C_o.append(nid)

    data.K = list(range(n_vehicles))
    data.U = list(range(n_vehicles))  # 一车一机
    data.R = list(range(trips_per_drone))

    # 距离参数 l_ij / wl_ij
    all_nodes = list(data.nodes.keys())
    for i in all_nodes:
        for j in all_nodes:
            if i == j:
                dist = 0.0
            else:
                ni, nj = data.nodes[i], data.nodes[j]
                dist = math.dist((ni.x, ni.y), (nj.x, nj.y))
            data.l_ij[(i, j)] = dist
            data.wl_ij[(i, j)] = data.w_detour * dist

    return data
