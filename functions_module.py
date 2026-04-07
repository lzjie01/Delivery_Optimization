"""函数模块
对应文档：3.2.3（满意度/惩罚），3.2.4（速度函数），3.2.5（能耗项）
"""

from __future__ import annotations

from typing import Tuple


def speed_time_dependent(t: float) -> float:
    """式(3.10) 电动车速度时间依赖函数（10次多项式）"""
    v = (
        -1.4e-19 * t**10
        + 2.11e-16 * t**9
        - 1.35e-13 * t**8
        + 4.78e-11 * t**7
        - 1.01e-8 * t**6
        + 1.3e-6 * t**5
        - 9.7413e-5 * t**4
        + 0.004 * t**3
        - 0.07 * t**2
        + 0.56 * t
        + 52.3
    )
    return max(10.0, v)


def utility_penalty_hard(T_i: float, EET_i: float, ELT_i: float, c1: float) -> Tuple[float, float, bool]:
    """式(3.1)(3.2) 硬时间窗满意度与惩罚"""
    if T_i < EET_i:
        return 0.0, c1 * (EET_i - T_i), True
    if EET_i <= T_i <= ELT_i:
        return 1.0, 0.0, True
    return 0.0, float("inf"), False


def utility_penalty_soft(
    T_i: float,
    EET_i: float,
    ET_i: float,
    LT_i: float,
    ELT_i: float,
    c1: float,
    c2: float,
    c3: float,
) -> Tuple[float, float, bool]:
    """式(3.3)(3.4) 软时间窗非对称梯形模糊满意度+惩罚"""
    if T_i < EET_i:
        u = 0.0
        p = c1 * (EET_i - T_i) + c2 * (ET_i - EET_i)
        return u, p, True
    if EET_i <= T_i < ET_i:
        u = (T_i - EET_i) / max(1e-9, (ET_i - EET_i))
        p = c2 * (ET_i - T_i)
        return u, p, True
    if ET_i <= T_i <= LT_i:
        return 1.0, 0.0, True
    if LT_i < T_i <= ELT_i:
        u = (ELT_i - T_i) / max(1e-9, (ELT_i - LT_i))
        p = c3 * (T_i - LT_i)
        return u, p, True
    return 0.0, float("inf"), False


def utility_penalty_open(_: float) -> Tuple[float, float, bool]:
    """开放时间窗：U(T_i)=1, P(T_i)=0"""
    return 1.0, 0.0, True


def vehicle_energy(distance_km: float, load_kg: float) -> float:
    """车辆能耗 e_ijk（工程化实现，对应表3.1中的 e_ijk）"""
    alpha = 0.18
    beta = 0.00025
    return max(0.0, alpha * distance_km + beta * distance_km * load_kg)


def drone_energy(distance_km: float, v_u: float, e1: float, e2: float, e3: float, hover_h: float = 0.0) -> float:
    """无人机起降/飞行/悬停能耗，对应式(3.44)-(3.46)核心项"""
    fly_h = distance_km / max(1e-9, v_u)
    return 2 * e1 + e2 * fly_h + e3 * max(0.0, hover_h)
