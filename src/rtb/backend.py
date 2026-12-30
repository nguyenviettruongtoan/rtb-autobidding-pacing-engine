"""Runtime ctypes GIL-free loader for the native C++17 RTB core with Python fallback."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from . import _ref
from .build_cpp import library_path

_LIB = None
CPP_AVAILABLE = False

AUCTION_SPA = 0
AUCTION_FPA = 1

ALGO_TRUTHFUL = 0
ALGO_STATIC = 1
ALGO_PID = 2
ALGO_OMD_BUDGET = 3
ALGO_OMD_DUAL = 4
ALGO_FPA_SHADED = 5


def _load_library():
    global _LIB, CPP_AVAILABLE
    p: Path = library_path()
    if not p.exists():
        return None
    try:
        lib = ctypes.CDLL(str(p))
    except OSError:
        return None

    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.rtb_run_single_agent.argtypes = [
        ctypes.c_int32, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, ctypes.c_int32,
    ]
    lib.rtb_run_single_agent.restype = ctypes.c_int32

    lib.rtb_run_multiagent_exchange.argtypes = [
        ctypes.c_int32, ctypes.c_int32, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_i32_p,
        ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.rtb_run_multiagent_exchange.restype = ctypes.c_int32

    lib.rtb_tatonnement_equilibrium.argtypes = [
        ctypes.c_int32, ctypes.c_int32, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_int32, ctypes.c_double,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.rtb_tatonnement_equilibrium.restype = ctypes.c_int32

    _LIB = lib
    CPP_AVAILABLE = True
    return lib


_load_library()


def active_backend() -> str:
    return "cpp17" if CPP_AVAILABLE else "python"


def _f64p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)) if arr.size > 0 else ctypes.POINTER(ctypes.c_double)()


def _i32p(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if arr.size > 0 else ctypes.POINTER(ctypes.c_int32)()


def run_single_agent(
    v_true: np.ndarray,
    v_hat: np.ndarray,
    comp_bid: np.ndarray,
    budget: float,
    roas_target: float = 1.25,
    reserve_price: float = 0.05,
    auction_type: int = AUCTION_SPA,
    algo_mode: int = ALGO_OMD_DUAL,
    init_mu: float = 1.0,
    eta_mu: float = 0.02,
    eta_lam: float = 0.015,
    kp: float = 4.0,
    ki: float = 0.08,
    kd: float = 0.5,
    trace_stride: int = 0,
    force_ref: bool = False,
) -> dict:
    vt = np.ascontiguousarray(v_true, dtype=np.float64)
    vh = np.ascontiguousarray(v_hat, dtype=np.float64)
    cb = np.ascontiguousarray(comp_bid, dtype=np.float64)
    n_imp = vt.size
    if force_ref or not CPP_AVAILABLE:
        return _ref.run_single_agent(
            vt, vh, cb, budget, roas_target, reserve_price, auction_type, algo_mode,
            init_mu, eta_mu, eta_lam, kp, ki, kd, trace_stride,
        )
    n_tr = (n_imp // trace_stride) if trace_stride > 0 else 0
    s_tr = np.zeros(n_tr, dtype=np.float64)
    m_tr = np.zeros(n_tr, dtype=np.float64)
    tv, ts, wr, ro, ef, fm, fl = (ctypes.c_double() for _ in range(7))
    rc = _LIB.rtb_run_single_agent(
        int(n_imp), _f64p(vt), _f64p(vh), _f64p(cb),
        float(budget), float(roas_target), float(reserve_price),
        int(auction_type), int(algo_mode),
        float(init_mu), float(eta_mu), float(eta_lam),
        float(kp), float(ki), float(kd),
        ctypes.byref(tv), ctypes.byref(ts), ctypes.byref(wr), ctypes.byref(ro),
        ctypes.byref(ef), ctypes.byref(fm), ctypes.byref(fl),
        _f64p(s_tr), _f64p(m_tr), int(trace_stride),
    )
    if rc != 0:
        raise RuntimeError(f"rtb_run_single_agent failed: {rc}")
    return {
        "total_val": float(tv.value),
        "total_spend": float(ts.value),
        "win_rate": float(wr.value),
        "roas": float(ro.value),
        "exhaust_frac": float(ef.value),
        "final_mu": float(fm.value),
        "final_lam": float(fl.value),
        "budget_util": float(ts.value) / budget,
        "roas_ok": float(ro.value) >= roas_target - 1e-3,
        "spend_trace": s_tr,
        "mu_trace": m_tr,
    }


def run_multiagent_exchange(
    v_mat: np.ndarray,
    vhat_mat: np.ndarray,
    budgets: np.ndarray,
    roas_targets: np.ndarray,
    algo_modes: np.ndarray,
    reserve_price: float = 0.05,
    auction_type: int = AUCTION_SPA,
    eta_mu: float = 0.02,
    eta_lam: float = 0.015,
    force_ref: bool = False,
) -> dict:
    vm = np.ascontiguousarray(v_mat, dtype=np.float64)
    vhm = np.ascontiguousarray(vhat_mat, dtype=np.float64)
    bg = np.ascontiguousarray(budgets, dtype=np.float64)
    rt = np.ascontiguousarray(roas_targets, dtype=np.float64)
    am = np.ascontiguousarray(algo_modes, dtype=np.int32)
    n_imp, n_ag = vm.shape
    if force_ref or not CPP_AVAILABLE:
        return _ref.run_multiagent_exchange(vm, vhm, bg, rt, am, reserve_price, auction_type, eta_mu, eta_lam)
    av = np.zeros(n_ag, dtype=np.float64)
    asp = np.zeros(n_ag, dtype=np.float64)
    aw = np.zeros(n_ag, dtype=np.float64)
    amu = np.zeros(n_ag, dtype=np.float64)
    rev, lw = ctypes.c_double(), ctypes.c_double()
    rc = _LIB.rtb_run_multiagent_exchange(
        int(n_imp), int(n_ag), _f64p(vm), _f64p(vhm), _f64p(bg), _f64p(rt), _i32p(am),
        float(reserve_price), int(auction_type), float(eta_mu), float(eta_lam),
        _f64p(av), _f64p(asp), _f64p(aw), _f64p(amu), ctypes.byref(rev), ctypes.byref(lw),
    )
    if rc != 0:
        raise RuntimeError(f"rtb_run_multiagent_exchange failed: {rc}")
    return {
        "agent_val": av,
        "agent_spend": asp,
        "agent_wins": aw,
        "agent_final_mu": amu,
        "exchange_rev": float(rev.value),
        "liquid_welfare": float(lw.value),
    }


def tatonnement_equilibrium(
    v_mat: np.ndarray,
    budgets: np.ndarray,
    roas_targets: np.ndarray,
    reserve_price: float = 0.05,
    auction_type: int = AUCTION_SPA,
    shade_factor: float = 1.0,
    max_iters: int = 120,
    step_size: float = 0.25,
    force_ref: bool = False,
) -> dict:
    vm = np.ascontiguousarray(v_mat, dtype=np.float64)
    bg = np.ascontiguousarray(budgets, dtype=np.float64)
    rt = np.ascontiguousarray(roas_targets, dtype=np.float64)
    n_imp, n_ag = vm.shape
    if force_ref or not CPP_AVAILABLE:
        return _ref.tatonnement_equilibrium(vm, bg, rt, reserve_price, auction_type, shade_factor, max_iters, step_size)
    mu = np.zeros(n_ag, dtype=np.float64)
    av = np.zeros(n_ag, dtype=np.float64)
    asp = np.zeros(n_ag, dtype=np.float64)
    rev, lw, mx = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
    rc = _LIB.rtb_tatonnement_equilibrium(
        int(n_imp), int(n_ag), _f64p(vm), _f64p(bg), _f64p(rt),
        float(reserve_price), int(auction_type), float(shade_factor), int(max_iters), float(step_size),
        _f64p(mu), _f64p(av), _f64p(asp), ctypes.byref(rev), ctypes.byref(lw), ctypes.byref(mx),
    )
    if rc != 0:
        raise RuntimeError(f"rtb_tatonnement_equilibrium failed: {rc}")
    return {
        "mu": mu,
        "agent_val": av,
        "agent_spend": asp,
        "exchange_rev": float(rev.value),
        "liquid_welfare": float(lw.value),
        "max_excess_spend": float(mx.value),
    }
