# -*- coding: utf-8 -*-
"""
Created on Mon Jan 29 14:53:10 2024

@author: wanglab2
"""
import scipy.optimize as sciopt
# import lmfit
from qick import QickConfig
import qick as qk
from pprint import pprint
from scipy import signal
import numpy as np
# import lmfit
import os
import time
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib.pyplot as pl
from tqdm import tqdm
import lmfit
import os
class RamseyProgram_with_drive(qk.AveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
        # self.c_rp=self.ch_page(cfg["ro_ch"])     # get register page for ro_ch
        # self.r_wait = 1
        self.r_phase2 = 6

        # self.r_wait1 = 2
        # self.r_wait2 = 1
        # self.r_wait3 = 3
        # self.r_phase = self.sreg(cfg["qubit_ch"], "phase")
        # print(self.r_phase)
        # self.r_wait2=self.sreg(cfg["ro_ch"], self.us2cycles(cfg["cav_length"]))
        # self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
        # self.regwi(self.q_rp, self.r_phase2, cfg['exp_phase'])
        # self.regwi(self.c_rp, self.r_wait3, 0)
        # self.regwi(self.q_rp, self.r_wait1, self.us2cycles(1))
        # self.regwi(self.c_rp, self.r_wait2, self.us2cycles(cfg["start"]+4))
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg["qubit_ch_nqz"]) #Qubit
        self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
        self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit

        
        for ch in cfg["output_ch"]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        self.f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        # f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        f_ge=self.freq2reg(cfg["f_ge_ZZ"], gen_ch=cfg["qubit_ch"])
        self.gap_t = self.cfg['start']

        self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
        self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
        self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])


        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma_ZZ"], length=cfg["sigma_ZZ"]*4)
            self.pi_half_Pulse_eg_kw_zero = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi2_gain_ZZ"], 
                                      waveform="qubit_pi2")
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma_ZZ"], length=cfg["sigma_ZZ"]*4)
            self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.cfg['exp_phase'],
                                      gain=cfg["pi2_gain_ZZ"], 
                                      waveform="qubit_pi2")
        elif cfg['pulse_type'] == 'square':
            # self.set_pulse_registers(ch=cfg["qubit_ch"], name="qubit_pi2", style="const", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                         length=cfg["sigma"]*4)
            
            self.pi_half_Pulse_eg_kw_zero = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, gain=cfg["pi2_gain_ZZ"], phase = 0,
                                      length=cfg["sigma_ZZ"]*4)
            self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, gain=cfg["pi2_gain_ZZ"], phase = self.cfg['exp_phase'],
                                      length=cfg["sigma_ZZ"]*4)
            
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma_ZZ"], length=cfg["sigma_ZZ"]*4,
                          delta = cfg['delta'], alpha = cfg['alpha_ZZ'])
            self.pi_half_Pulse_eg_kw_zero = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi2_gain_ZZ"], 
                                      waveform="qubit_pi2")
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma_ZZ"], length=cfg["sigma_ZZ"]*4,
                          delta = cfg['delta'], alpha = cfg['alpha_ZZ'])
            self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.cfg['exp_phase'],
                                      gain=cfg["pi2_gain_ZZ"], 
                                      waveform="qubit_pi2")
        
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma_ZZ"], length=cfg["sigma_ZZ"]*4)
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi_gain_ZZ"], 
                                      waveform="qubit")
        
        elif cfg['pulse_type'] == 'square':
            # self.set_pulse_registers(ch=cfg["qubit_ch"], name="qubit", style="const", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                         length=cfg["sigma"]*4)
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, gain=cfg["pi_gain_ZZ"], 
                                      length=cfg["sigma_ZZ"]*4)
            
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma_ZZ"], length=cfg["sigma_ZZ"]*4,
                          delta = cfg['delta'], alpha = cfg['alpha_ZZ'])
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi_gain_ZZ"], 
                                      waveform="qubit")
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
        #                           phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
        #                           gain=cfg["pi2_gain"], 
        #                           waveform="qubit_pi2")
        
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
        #                           phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
        #                           gain=cfg["pi_gain"], 
        #                           waveform="qubit")
        
        
        self.set_pulse_registers(**self.pi_half_Pulse_eg_kw_zero)            
        self.set_pulse_registers(**self.piPulse_eg_kw)
        
        self.ro_pulse = dict(ch=cfg["ro_ch"], style="const", freq=self.f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        self.set_pulse_registers(**self.ro_pulse)    
        
        self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                  length=cfg["drive_length"])
                                 # length=self.r_wait2) #???
        self.set_pulse_registers(**self.stark_transmon)
        
        self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                  length=cfg["drive_length"])
                                 # length=self.r_wait2) #???
        self.set_pulse_registers(**self.stark_fluxonium)        
        
        # self.start = self.cfg['start']
        # self.delay = self.cfg['delay']
        
        self.sync_all(self.us2cycles(200))

    def body(self):
        # self.regwi(self.q_rp, self.r_phase, 0)
        self.pulse(ch=self.cfg["fluxonium_stark_ch"])
        self.pulse(ch=self.cfg["trans_stark_ch"])
        # self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        # self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
        # self.sync_all()
        # self.sync(self.q_rp,self.r_wait)

        # self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        # self.sync_all(self.us2cycles(0.05))
        
        
        self.setup_and_pulse(**self.pi_half_Pulse_eg_kw_zero,t=self.us2cycles(0.4))
        # self.pulse(ch=self.cfg["qubit_ch"])
        # self.sync(self.q_rp,self.r_wait)
        
        for i in range(self.cfg['N_echo'] - 1):
            self.setup_and_pulse(**self.piPulse_eg_kw,t=self.us2cycles(0.4)+self.gap_t*(2*i+1))
            # self.pulse(ch=self.cfg["qubit_ch"])
            # self.sync(self.q_rp,self.r_wait)
            # self.sync(self.q_rp,self.r_wait)
        self.setup_and_pulse(**self.piPulse_eg_kw,t=self.us2cycles(0.4)+self.gap_t*(2*self.cfg['N_echo']-1))
        # self.setup_and_pulse(**self.pi_half_Pulse_eg_kw)
        # self.setup_and_pulse(**self.pi_half_Pulse_eg_kw)

        # self.pulse(ch=self.cfg["qubit_ch"])
        # self.sync(self.q_rp,self.r_wait)
        
        # self.set_pulse_registers(**self.pi_half_Pulse_eg_kw)
        # self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
        # self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
        # self.setup_and_pulse(**self.pi_half_Pulse_eg_kw)
        self.setup_and_pulse(**self.pi_half_Pulse_eg_kw,t=self.us2cycles(0.4)+self.gap_t*2*self.cfg['N_echo'])
        self.sync_all(self.us2cycles(0.05))

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        

