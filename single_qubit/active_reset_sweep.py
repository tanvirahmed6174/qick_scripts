# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 12:26:25 2025

@author: Tanvir
"""

import numpy as np
import matplotlib.pyplot as plt
import qick.averager_program as qk
import os
import time

class ActiveResetProgram(qk.RAveragerProgram):        
    def initialize(self):
        cfg = self.cfg
        
        self.q_rp = self.ch_page(self.cfg["qubit_ch"])      # get register page for qubit_ch
        self.r_gain = self.sreg(cfg["qubit_ch"], "gain")    # get frequency register for qubit_ch  
        self.r_gain2 = 4
        self.regwi(self.q_rp, self.r_gain2, cfg["start"])        

        # Set threshold register (arbitrary register 6 used here)
        self.r_thresh = 6
        self.regwi(0, self.r_thresh, cfg["reset_threshold"])
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg["ro_ch_nqz"]) # Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg["qubit_ch_nqz"]) # Qubit
        
        for ch in [0]: # configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res = self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0)
        f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # Add DRAG pulse
        self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                      alpha=cfg['alpha'], delta=cfg['delta'])
        
        # Initialize Qubit Pulse registers
        self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
                                 waveform="qubit")
        
        # Initialize Readout Pulse registers
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], 
                                 gain=cfg["ro_gain"], length=cfg["ro_length"])        
        
        self.sync_all(self.us2cycles(500))

    def body(self):
        self.mathi(self.q_rp, self.r_gain, self.r_gain2, "+", 0)
        
        # 1. Play probe pulse (excite qubit)
        self.pulse(ch=self.cfg["qubit_ch"])  
        self.sync_all(self.us2cycles(0.05))
        
        # 2. Initial Measurement
        self.measure(pulse_ch=self.cfg["ro_ch"], 
                     adcs=[0],
                     wait=True,
                     adc_trig_offset=self.cfg["adc_trig_offset"])
        
        self.wait_all(200) 
        self.sync_all(self.us2cycles(self.cfg['ar_delay']))

        # 3. Active Reset Loop
        for ireset in range(self.cfg['readouts_per_experiment']-1):
            self.read(0, 0, "lower", 2) # Read I accumulator into reg 2
            self.read(0, 0, "upper", 3) # Read Q accumulator into reg 3 (unused in logic)
    
            # Conditional Logic:
            # If reg 2 (I value) < threshold, Jump to label 'after_reset'.
            # This implies < threshold is the Ground state (no reset needed).
            self.condj(0, 2, '<', self.r_thresh, 'after_reset%s'%(ireset)) 
            
            # If we didn't jump, we are in Excited state -> Play PI pulse
            self.regwi(self.q_rp, self.r_gain, int(self.cfg["pi_gain"])) 
            self.pulse(ch=self.cfg["qubit_ch"])
            
            self.label('after_reset%s'%(ireset))
          
            self.sync_all(self.us2cycles(0.05)) 

            # Verification Measurement
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            
            self.wait_all(200) 
            self.sync_all(self.us2cycles(self.cfg['relax_delay']))

    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) 


def run_active_reset_check(soc, soccfg, full_config, plot=True, save_path=None):
    """
    Runs the Active Reset protocol and returns the reset fidelity.
    
    Args:
        soc: The QickSoc instance.
        soccfg: The QickConfig instance.
        full_config: Dictionary containing all hw, readout, and qubit params.
        plot: Boolean, whether to generate plots.
        save_path: String, directory to save plots/data. If None, defaults to C:\_Data.

    Returns:
        final_reset_fidelity: The probability of the qubit being in the ground state after reset.
    """
    
    # Ensure derived configs are set
    config = full_config.copy()
    config["reset_threshold"] = int(config["threshold"] * config["ro_length"])
    
    # Run the program
    areset = ActiveResetProgram(soccfg, config)
    expt_pts, avgi, avgq = areset.acquire(soc, 
                                          readouts_per_experiment=config['readouts_per_experiment'], 
                                          save_experiments=None, 
                                          load_pulses=True, 
                                          progress=True)
    
    # Calculate Statistics based on the LAST readout (verification)
    # Assumption: Data < threshold indicates Ground State (Success)
    last_readout_index = config['readouts_per_experiment'] - 1
    final_i_data = avgi[0][last_readout_index]
    
    # Calculate percentage of shots below threshold
    final_reset_fidelity = np.sum(final_i_data < config["threshold"]) / len(final_i_data)

    if plot:
        _generate_plots(config, avgi, avgq, expt_pts, final_reset_fidelity, save_path)

    return final_reset_fidelity


# def _generate_plots(config, avgi, avgq, expt_pts, reset_rate, save_path):
#     """Internal helper to handle the plotting logic."""
    
#     if save_path is None:
#         date_str = time.strftime('%Y%m%d/%H%M%S', time.localtime())
#         save_path = os.path.join(r'C:\_Data', f'images/{date_str}')
    
#     if not os.path.isdir(save_path):
#         os.makedirs(save_path)

#     # Plot 1: Trajectories (if stepping)
#     if config['step'] != 0:    
#         plt.figure()
#         plt.title(f"Active Reset ro_phase = {config.get('ro_phase', 0)}")
#         plt.xlabel("Pulse Amplitude")
#         plt.ylabel("Qubit Population")
#         plt.plot(expt_pts, avgi[0][0], 'o-', label="pre-reset I")
#         for ireset in range(config['readouts_per_experiment']-1):
#             plt.plot(expt_pts, avgi[0][ireset + 1], 'o-', label=f"post-reset {ireset + 1} I")
#         plt.legend()
#         plt.savefig(os.path.join(save_path, 'active_reset_trace.png'))
#         plt.close()

#     # Plot 2: IQ Scatter and Histograms
#     plt.figure(figsize=(6, 10))
    
#     # Subplot 1: Scatter
#     plt.subplot(211)
#     plt.title(f"Active Reset (Fidelity: {reset_rate:.3f})")
#     plt.xlabel("I")
#     plt.ylabel("Q")
#     plt.axvline(config["threshold"], color='r', linestyle='--')
#     plt.scatter(avgi[0][0], avgq[0][0], s=2, label="pre-reset", alpha=0.3)
    
#     for ireset in range(config['readouts_per_experiment']-1):
#         plt.scatter(avgi[0][ireset + 1], avgq[0][ireset + 1], s=2, label=f"post-reset {ireset + 1}")
#     plt.legend()

#     # Subplot 2: Histogram
#     plt.subplot(212)
#     numbins = 50
#     all_i = np.concatenate(avgi[0]) # Flatten to find reasonable range
#     xlims = [np.min(all_i), np.max(all_i)]
    
#     plt.axvline(config["threshold"], color='r', linestyle='--')
#     plt.hist(avgi[0][0], bins=numbins, range=xlims, label='pre_reset', alpha=0.5)
    
#     for ireset in range(config['readouts_per_experiment']-1):
#         curr_data = avgi[0][ireset + 1]
#         curr_rate = np.sum(curr_data < config["threshold"]) / len(curr_data)
#         plt.hist(curr_data, bins=numbins, range=xlims, 
#                  label=f"post-reset {ireset+1} (Rate: {curr_rate:.3f})", alpha=0.5)

#     plt.xlabel('I (a.u.)')     
#     plt.legend()
#     plt.savefig(os.path.join(save_path, 'active_reset_hist.png'))
#     plt.show()

def _generate_plots(config, avgi, avgq, expt_pts, reset_rate, save_path):
    """Internal helper to handle the plotting logic."""
    
    # Get current time info
    current_time = time.localtime()
    date_str = time.strftime('%Y%m%d', current_time)
    time_str = time.strftime('%H%M%S', current_time)

    # Default path logic: C:\_Data\images\YYYYMMDD\
    if save_path is None:
        save_path = os.path.join(r'C:\_Data', f'images/{date_str}')
    
    if not os.path.isdir(save_path):
        os.makedirs(save_path)

    # Plot 1: Trajectories (if stepping)
    if config['step'] != 0:    
        plt.figure()
        plt.title(f"Active Reset ro_phase = {config.get('ro_phase', 0)}")
        plt.xlabel("Pulse Amplitude")
        plt.ylabel("Qubit Population")
        plt.plot(expt_pts, avgi[0][0], 'o-', label="pre-reset I")
        for ireset in range(config['readouts_per_experiment']-1):
            plt.plot(expt_pts, avgi[0][ireset + 1], 'o-', label=f"post-reset {ireset + 1} I")
        plt.legend()
        
        # Filename format: HHMMSS_active_reset_trace.png
        plt.savefig(os.path.join(save_path, f'{time_str}_active_reset_trace.png'))
        plt.close()

    # Plot 2: IQ Scatter and Histograms
    plt.figure(figsize=(6, 10))
    
    # Subplot 1: Scatter
    plt.subplot(211)
    plt.title(f"Active Reset (Fidelity: {reset_rate:.3f})")
    plt.xlabel("I")
    plt.ylabel("Q")
    plt.axvline(config["threshold"], color='r', linestyle='--')
    plt.scatter(avgi[0][0], avgq[0][0], s=2, label="pre-reset", alpha=0.3)
    
    for ireset in range(config['readouts_per_experiment']-1):
        plt.scatter(avgi[0][ireset + 1], avgq[0][ireset + 1], s=2, label=f"post-reset {ireset + 1}")
    plt.legend()

    # Subplot 2: Histogram
    plt.subplot(212)
    numbins = 50
    all_i = np.concatenate(avgi[0]) # Flatten to find reasonable range
    xlims = [np.min(all_i), np.max(all_i)]
    
    plt.axvline(config["threshold"], color='r', linestyle='--')
    plt.hist(avgi[0][0], bins=numbins, range=xlims, label='pre_reset', alpha=0.5)
    
    for ireset in range(config['readouts_per_experiment']-1):
        curr_data = avgi[0][ireset + 1]
        curr_rate = np.sum(curr_data < config["threshold"]) / len(curr_data)
        plt.hist(curr_data, bins=numbins, range=xlims, 
                 label=f"post-reset {ireset+1} (Rate: {curr_rate:.3f})", alpha=0.5)

    plt.xlabel('I (a.u.)')     
    plt.legend()
    
    # Filename format: HHMMSS_active_reset_hist.png
    plt.savefig(os.path.join(save_path, f'{time_str}_active_reset_hist.png'))
    plt.show()