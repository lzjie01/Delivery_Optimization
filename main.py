from __future__ import annotations

import argparse
import json
from pathlib import Path

from strict_solver_module import solve_instance_strict


def main():
    parser = argparse.ArgumentParser(description="严格模型求解入口")
    parser.add_argument(
        "--n-customers",
        type=int,
        default=None,
        help="客户抽样数；使用全量客户",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    coord = root / "地点坐标.csv"
    info = root / "信息.txt"

    sample_desc = "全量客户" if args.n_customers is None else f"抽样客户数={args.n_customers}"
    print(f"[MAIN] 开始运行严格模型求解，{sample_desc}...")

    strict = None
    try:
        strict = solve_instance_strict(
            str(coord),
            str(info),
            n_customers_sample=args.n_customers,
            n_vehicles=4,
            n_trips=3,
            time_limit_sec=7200,
            mip_gap=0.03,
            verbose=True,
        )
        print("[MAIN] 严格模型求解完成。")
    except RuntimeError as e:
        strict = {"feasible": False, "status": "runtime_error", "message": str(e)}
        print("[MAIN] 严格模型求解失败：", str(e))

    print("\n" + "=" * 90)
    print("严格模型（文档3.2.5）结果")
    print("=" * 90)
    print(f"可行性: {strict.get('feasible')}")
    print(f"状态: {strict.get('status')}")
    if strict.get("feasible"):
        print(f"总成本 MinC: {strict.get('objective_cost')}")
        print(f"总满意度 MaxU: {strict.get('objective_utility')}")
    else:
        print(f"信息: {strict.get('message', '无')}")

    strict_output_file = root / "strict_solution_output.json"
    strict_output_file.write_text(json.dumps(strict, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n严格模型结果已写入: {strict_output_file}")


if __name__ == "__main__":
    main()
