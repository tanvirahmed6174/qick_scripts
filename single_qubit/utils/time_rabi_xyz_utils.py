# -*- coding: utf-8 -*-
"""
Created on Tue Oct 14 12:38:20 2025

@author: Tanvir
"""

# time_rabi_utils.py
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ------------------- assignment correction (optional) -------------------

def build_assignment_correction(shots_g, shots_e, min_det=0.02, ridge=0.0):
    """
    Build inverse confusion matrix Minv from |0>, |1> reference shots.
    If ill-conditioned (det < min_det), returns None (skip correction).
    """
    shots_g = np.asarray(shots_g).ravel()
    shots_e = np.asarray(shots_e).ravel()

    eps0 = shots_g.mean()          # P(report 1 | true 0)
    eps1 = 1.0 - shots_e.mean()    # P(report 0 | true 1)

    # Confusion matrix
    M = np.array([[1-eps0, eps1],
                  [eps0,   1-eps1]], dtype=float)

    detM = 1.0 - (eps0 + eps1)
    if detM < min_det:
        print(f"[assign-corr] WARNING: det(M)≈{detM:.4f}. "
              f"eps0={eps0:.3f}, eps1={eps1:.3f}. Skipping correction.")
        return None

    if ridge > 0.0:
        M = (1-2*ridge)*M + ridge*np.eye(2)

    return np.linalg.inv(M)

def populations_from_shots(shots, Minv=None):
    """
    shots: 0/1 array (1 means 'excited' bin).
    Returns (P0, P1, sigma=<σz>, stderr_P1, stderr_sigma).
    """
    shots = np.asarray(shots).ravel()
    N = max(1, shots.size)
    p1m = shots.mean()
    p0m = 1.0 - p1m

    if Minv is not None:
        p_true = Minv @ np.array([p0m, p1m])
        P0 = float(np.clip(p_true[0], 0.0, 1.0))
        P1 = 1.0 - P0
    else:
        P0, P1 = p0m, p1m

    sigma = P0 - P1
    se_P1 = np.sqrt(P1*(1-P1)/N)
    se_sig = 2*se_P1
    return P0, P1, sigma, se_P1, se_sig

# ------------------- compatibility helpers -------------------

def extract_measured_population(acq_return, g_avg=None, e_avg=None):
    """
    Accepts acquire() returns in either form and outputs uncorrected P1_meas:
      (x_pts, shots_bits)       -> mean(bits)
      (x_pts, avgi, avgq)       -> if g_avg/e_avg provided, do projection; else use avgi[0][0]
    Returns (x_pts, P1_meas).
    """
    if len(acq_return) == 2:
        x_pts, shots = acq_return
        P1 = np.asarray(shots).ravel().mean()
        return np.asarray(x_pts), float(P1)

    if len(acq_return) == 3:
        x_pts, avgi, avgq = acq_return
        z = avgi[0][0] + 1j*avgq[0][0]
        if (g_avg is not None) and (e_avg is not None):
            # project onto g->e axis and normalize to [0,1]
            v = (e_avg - g_avg) / np.abs(e_avg - g_avg)
            proj = np.real((z - g_avg) * np.conj(v))
            P1 = np.clip(proj / np.abs(e_avg - g_avg), 0.0, 1.0)
        else:
            # fall back: assume avgi already scaled like population (as in your power-Rabi)
            P1 = float(avgi[0][0])
        return np.asarray(x_pts), float(P1)

    raise RuntimeError(f"Unexpected acquire() return format: len={len(acq_return)}")

# ------------------- main driver and plotting -------------------

def run_time_rabi_xyz(soc, soccfg, ProgramCls, base_cfg,
                      t_start_cyc, t_end_cyc, n_pts,
                      reps=1000, rounds=1, relax_us=300,
                      threshold=None,
                      do_assignment_correction=False,
                      use_iq_projection=False):
    """
    Runs Time-Rabi across Z, X, Y. y-axis is UNCORRECTED by default.
    If do_assignment_correction=True, builds Minv from Z-basis |0>,|1> shots (if available).
    If use_iq_projection=True and acquire returns avgi/avgq, we use g/e centroids to normalize.
    """
    times_cyc = np.linspace(t_start_cyc, t_end_cyc, n_pts, dtype=int)

    # Optional: build assignment correction Minv (Z-basis)
    Minv = None
    if do_assignment_correction:
        cfg_g = {**base_cfg, "pulse_length": 1, "qubit_gain": 0,
                 "basis": "Z", "reps": reps, "rounds": rounds, "relax_delay": relax_us}
        prog_g = ProgramCls(soccfg, cfg_g)
        _, shots_g = prog_g.acquire(soc, load_pulses=True, progress=False, threshold=threshold)

        cfg_e = {**base_cfg,
                 "pulse_length": int(base_cfg.get("rot_length", max(1, t_start_cyc))),
                 "qubit_gain": base_cfg["pi_gain"],
                 "basis": "Z", "reps": reps, "rounds": rounds, "relax_delay": relax_us}
        prog_e = ProgramCls(soccfg, cfg_e)
        _, shots_e = prog_e.acquire(soc, load_pulses=True, progress=False, threshold=threshold)

        Minv = build_assignment_correction(shots_g, shots_e)

    # If we want IQ projection normalization (for averaged IQ path), get centroids
    g_avg = e_avg = None
    if use_iq_projection:
        # |0>
        cfg_g = {**base_cfg, "pulse_length": 1, "qubit_gain": 0, "basis": "Z",
                 "reps": reps, "rounds": rounds, "relax_delay": relax_us}
        prog_g = ProgramCls(soccfg, cfg_g)
        ret_g = prog_g.acquire(soc, load_pulses=True, progress=False)
        _, gI, gQ = ret_g
        g_avg = gI[0][0] + 1j*gQ[0][0]
        # |1>
        cfg_e = {**base_cfg,
                 "pulse_length": int(base_cfg.get("rot_length", max(1, t_start_cyc))),
                 "qubit_gain": base_cfg["pi_gain"], "basis": "Z",
                 "reps": reps, "rounds": rounds, "relax_delay": relax_us}
        prog_e = ProgramCls(soccfg, cfg_e)
        ret_e = prog_e.acquire(soc, load_pulses=True, progress=False)
        _, eI, eQ = ret_e
        e_avg = eI[0][0] + 1j*eQ[0][0]

    # Sweep
    results = {'Z': [], 'X': [], 'Y': []}
    for basis in ['Z', 'X', 'Y']:
        arr = []
        for L in tqdm(times_cyc, desc=f"Basis {basis}"):
            cfg = {**base_cfg,
                   "pulse_length": int(L),
                   "basis": basis,
                   "reps": reps, "rounds": rounds, "relax_delay": relax_us}
            prog = ProgramCls(soccfg, cfg)

            ret = prog.acquire(soc, load_pulses=True, progress=False, threshold=threshold)
            x_pts, P1_meas = extract_measured_population(ret, g_avg=g_avg, e_avg=e_avg)

            if Minv is None:
                # Uncorrected population or expectation, your choice:
                val = 1.0 - 2.0*P1_meas      # "expectation-like" (uncorrected)
            else:
                # Corrected expectation:
                _, _, sigma, _, _ = populations_from_shots(ret[1], Minv=Minv) if len(ret)==2 \
                                    else populations_from_shots((ret[1]>0).astype(int), Minv=Minv)
                val = sigma
            arr.append(val)
        results[basis] = np.array(arr)

    times_ns = soccfg.cycles2us(times_cyc, gen_ch=base_cfg["qubit_ch"]) * 1000.0
    return times_ns, results

def plot_rabi_xyz(times_ns, results, y_label=r"Expectation $\tilde{\sigma}=1-2P_1$ (uncorr)"):
    plt.figure(figsize=(7,4))
    for b, lab in zip(['Z','X','Y'], [r'Z', r'X', r'Y']):
        plt.plot(times_ns, results[b], 'o-', label=lab)
    plt.xlabel("Drive length (ns)")
    plt.ylabel(y_label)
    plt.title("Time-Rabi in Z, X, Y")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
