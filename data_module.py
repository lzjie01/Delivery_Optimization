from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import csv
import math
import random


@dataclass
class Node:
    node_id: int
    x: float
    y: float
    demand: float
    node_type: str  # depot / hard / soft / open
    eet: Optional[float] = None
    et: Optional[float] = None
    lt: Optional[float] = None
    elt: Optional[float] = None


@dataclass
class ModelParams:
    # 表3.1参数（核心）
    T0: float = 8.0
    T1: float = 18.0
    w_detour: float = 1.2

    c_k: float = 300.0
    c_u: float = 3.0
    c_0: float = 1.0
    c_1: float = 4.0
    c_2: float = 2.0
    c_3: float = 3.0

    e1: float = 0.005
    e2: float = 0.8
    e3: float = 0.5

    Q_k: float = 1000.0
    Q_u: float = 5.0
    B_k: float = 86.0
    # 无人机电池容量按小时等效能量标定
    B_u: float = 0.4
    eps_k: float = 0.2
    eps_u: float = 0.2

    v_u: float = 80.0
    t_s: float = 1.0 / 30.0
    t1: float = 1.0 / 120.0
    t2: float = 1.0 / 60.0
    M: float = 1e5

    # 车辆能耗经验参数（对应文档提到的式(1.8)，此处工程化表达）
    veh_energy_alpha: float = 0.18
    veh_energy_beta: float = 0.00025


@dataclass
class Instance:
    params: ModelParams
    depots: Dict[int, Node]
    customers: Dict[int, Node]
    hard_customers: List[int]
    soft_customers: List[int]
    open_customers: List[int]
    K: List[int]
    U: List[int]
    R: List[int]

    l_ij: Dict[Tuple[int, int], float] = field(default_factory=dict)
    wl_ij: Dict[Tuple[int, int], float] = field(default_factory=dict)

    def all_nodes(self) -> Dict[int, Node]:
        d = {}
        d.update(self.depots)
        d.update(self.customers)
        return d


def _safe_float(v: str) -> Optional[float]:
    if v is None:
        return None
    vv = str(v).strip()
    if vv == "":
        return None
    return float(vv)


def _node_type(eet: Optional[float], et: Optional[float], lt: Optional[float], elt: Optional[float]) -> str:
    # 按文档定义三类客户：硬/软/开放
    if et is not None and lt is not None and eet is None and elt is None:
        return "hard"
    if eet is not None and et is not None and lt is not None and elt is not None:
        return "soft"
    return "open"


def _fill_time_window_by_type(tp: str, eet, et, lt, elt):
    if tp == "hard":
        # 对硬窗，数据仅给ET/LT时，将其映射为[EET, ELT]
        eet_f = et if eet is None else eet
        elt_f = lt if elt is None else elt
        return eet_f, et, lt, elt_f
    if tp == "open":
        return None, None, None, None
    return eet, et, lt, elt


def _build_distance_matrix(depots: Dict[int, Node], customers: Dict[int, Node], w_detour: float):
    all_nodes = {**depots, **customers}
    ids = list(all_nodes.keys())
    l_ij: Dict[Tuple[int, int], float] = {}
    wl_ij: Dict[Tuple[int, int], float] = {}
    for i in ids:
        for j in ids:
            if i == j:
                l_ij[(i, j)] = 0.0
                wl_ij[(i, j)] = 0.0
            else:
                dx = all_nodes[i].x - all_nodes[j].x
                dy = all_nodes[i].y - all_nodes[j].y
                dist = math.hypot(dx, dy)
                l_ij[(i, j)] = dist
                wl_ij[(i, j)] = w_detour * dist
    return l_ij, wl_ij


def _read_customers_csv(coord_csv_path: str) -> List[Dict[str, str]]:
    # 文件第一行是"CUSTOMERS,"，第二行才是表头
    rows: List[Dict[str, str]] = []
    with open(coord_csv_path, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    if len(lines) < 2:
        return rows

    reader = csv.DictReader(lines[1:])
    for r in reader:
        rows.append(r)
    return rows


def load_instance(
    coord_csv_path: str,
    info_txt_path: str,
    params: Optional[ModelParams] = None,
    n_customers_sample: int = 40,
    n_vehicles: int = 3,
    n_trips: int = 3,
    seed: int = 42,
) -> Instance:
    """加载数据并构建集合 D/C/Ch/Cs/Co/K/U/R。"""
    random.seed(seed)
    params = params or ModelParams()

    coord_rows = _read_customers_csv(coord_csv_path)
    lines = [ln.strip() for ln in open(info_txt_path, "r", encoding="utf-8").read().splitlines() if ln.strip()]

    # 解析DEPOT坐标（信息文件）
    dep_start = lines.index("DEPOTS,") + 2
    depot_rows = lines[dep_start: dep_start + 2]
    depots: Dict[int, Node] = {}
    depot_base_id = 10000
    for idx, row in enumerate(depot_rows):
        parts = row.split(",")
        x, y = float(parts[1]), float(parts[2])
        nid = depot_base_id + idx
        depots[nid] = Node(node_id=nid, x=x, y=y, demand=0.0, node_type="depot")

    customers: Dict[int, Node] = {}
    for r in coord_rows:
        cid = int(r["id"])
        eet = _safe_float(r.get("EET", ""))
        et = _safe_float(r.get("ET", ""))
        lt = _safe_float(r.get("LT", ""))
        elt = _safe_float(r.get("ELT", ""))
        tp = _node_type(eet, et, lt, elt)
        eet, et, lt, elt = _fill_time_window_by_type(tp, eet, et, lt, elt)

        demand = random.uniform(1.0, 20.0)
        customers[cid] = Node(
            node_id=cid,
            x=float(r["x-coord"]),
            y=float(r["y-coord"]),
            demand=demand,
            node_type=tp,
            eet=eet,
            et=et,
            lt=lt,
            elt=elt,
        )

    # 为示例可运行，默认抽样小规模客户
    sample_ids = sorted(customers.keys())[:n_customers_sample]
    customers = {i: customers[i] for i in sample_ids}

    hard_customers = [i for i, n in customers.items() if n.node_type == "hard"]
    soft_customers = [i for i, n in customers.items() if n.node_type == "soft"]
    open_customers = [i for i, n in customers.items() if n.node_type == "open"]

    K = list(range(n_vehicles))
    U = list(range(n_vehicles))  # 每车1机
    R = list(range(1, n_trips + 1))

    l_ij, wl_ij = _build_distance_matrix(depots, customers, params.w_detour)

    return Instance(
        params=params,
        depots=depots,
        customers=customers,
        hard_customers=hard_customers,
        soft_customers=soft_customers,
        open_customers=open_customers,
        K=K,
        U=U,
        R=R,
        l_ij=l_ij,
        wl_ij=wl_ij,
    )
