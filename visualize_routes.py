from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


def read_customers(coord_csv: Path) -> Dict[int, Tuple[float, float]]:
    rows: Dict[int, Tuple[float, float]] = {}
    with coord_csv.open("r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    reader = csv.DictReader(lines[1:])
    for r in reader:
        cid = int(r["id"])
        rows[cid] = (float(r["x-coord"]), float(r["y-coord"]))
    return rows


def read_depots(info_txt: Path) -> Dict[int, Tuple[float, float]]:
    lines = [ln.strip() for ln in info_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    start = lines.index("DEPOTS,") + 2
    dep_rows = lines[start : start + 2]
    depots: Dict[int, Tuple[float, float]] = {}
    for idx, row in enumerate(dep_rows):
        parts = row.split(",")
        depots[10000 + idx] = (float(parts[1]), float(parts[2]))
    return depots


def path_to_arcs(path: List[int]) -> List[Tuple[int, int]]:
    return [(path[i], path[i + 1]) for i in range(len(path) - 1)]


def normalize_vehicle_arcs(vehicle_paths: Dict[str, object]) -> Dict[str, List[Tuple[int, int]]]:
    out: Dict[str, List[Tuple[int, int]]] = {}
    for k, v in vehicle_paths.items():
        if isinstance(v, list) and v and isinstance(v[0], int):
            out[k] = path_to_arcs(v)
        elif isinstance(v, list) and v and isinstance(v[0], list) and len(v[0]) == 2:
            out[k] = [(int(a), int(b)) for a, b in v]
        else:
            out[k] = []
    return out


def normalize_drone_arcs(drone_paths: Dict[str, object]) -> Dict[str, List[Tuple[int, int]]]:
    out: Dict[str, List[Tuple[int, int]]] = {}
    for k, v in drone_paths.items():
        if isinstance(v, list) and v and isinstance(v[0], int):
            out[k] = path_to_arcs(v)
        elif isinstance(v, list) and v and isinstance(v[0], list) and len(v[0]) == 2:
            out[k] = [(int(a), int(b)) for a, b in v]
        else:
            out[k] = []
    return out


def main() -> None:
    root = Path(__file__).resolve().parent
    coord_csv = root / "地点坐标.csv"
    info_txt = root / "信息.txt"
    strict_json = root / "strict_solution_output.json"
    out_png = root / "strict_routes.png"

    data = json.loads(strict_json.read_text(encoding="utf-8"))
    if not data.get("feasible", False):
        raise RuntimeError("严格模型结果不可行或无结果，无法绘图。")

    customer_xy = read_customers(coord_csv)
    depot_xy = read_depots(info_txt)
    all_xy = {**depot_xy, **customer_xy}

    veh_paths_raw = data.get("vehicle_paths", {})
    drn_paths_raw = data.get("drone_paths", {})
    veh_arcs = normalize_vehicle_arcs(veh_paths_raw)
    drn_arcs = normalize_drone_arcs(drn_paths_raw)

    fig, ax = plt.subplots(figsize=(12, 8))

    # 客户点
    cx = [xy[0] for _, xy in customer_xy.items()]
    cy = [xy[1] for _, xy in customer_xy.items()]
    ax.scatter(cx, cy, s=22, c="#8a8f98", alpha=0.6, label="Customers")

    # depot
    for did, (x, y) in depot_xy.items():
        ax.scatter([x], [y], s=160, c="#d62728", marker="s")
        ax.text(x + 1.3, y + 1.3, f"Depot {did}", fontsize=9, color="#d62728")

    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#17becf", "#bcbd22"]

    # 车辆路径
    for idx, (vk, arcs) in enumerate(veh_arcs.items()):
        color = palette[idx % len(palette)]
        first = True
        for i, j in arcs:
            if i not in all_xy or j not in all_xy:
                continue
            x1, y1 = all_xy[i]
            x2, y2 = all_xy[j]
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=2.2, alpha=0.9, label=f"Vehicle {vk}" if first else None)
            first = False

    # 无人机路径（虚线）
    for idx, (dk, arcs) in enumerate(drn_arcs.items()):
        color = palette[idx % len(palette)]
        first = True
        for i, j in arcs:
            if i not in all_xy or j not in all_xy:
                continue
            x1, y1 = all_xy[i]
            x2, y2 = all_xy[j]
            ax.plot([x1, x2], [y1, y2], color=color, linewidth=1.8, alpha=0.9, linestyle="--", label=f"Drone {dk}" if first else None)
            first = False

    ax.set_title("Strict Model Routing Visualization", fontsize=14)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, dpi=220)
    print(f"路径图已保存: {out_png}")


if __name__ == "__main__":
    main()
