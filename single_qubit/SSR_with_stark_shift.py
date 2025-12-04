# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 14:46:57 2024

@author: wanglab2
"""
import Pyro4
# import sys
# sys.path.append('../qick/qick_lib/')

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

class SingleShotProgram(qk.RAveragerProgram):
    def __init__(self, soccfg, cfg, prePulse_ge=False, stark_shift=False):
    
        self.cfg = cfg
        self.prePulse_ge = prePulse_ge
        self.stark_shift = stark_shift
        super().__init__(soccfg, self.cfg)
    def initialize(self):
        cfg=self.cfg
        self.r_thresh = 6
        # self.regwi(0,self.r_thresh,cfg["reset_threshold"])            
   
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"][cfg["readout_qubit"]], nqz=cfg['qubit_ch_nqz'][cfg["readout_qubit"]])
        for ch in [0,1]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                 freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
        print(self.prePulse_ge)
        # if self.prePulse_ge:                
        #     cfg["start"]=cfg["pi_gain"]#0
        # else:
        # cfg["start"]=0   
        # cfg["step"]=cfg["pi_gain"]
        # cfg["reps"]=cfg["shots"]
        # cfg["expts"]=2
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"][cfg["readout_qubit"]])     # get register page for qubit_ch
        self.r_gain=self.sreg(cfg["qubit_ch"][cfg["readout_qubit"]], "gain")   # get frequency register for qubit_ch    
        self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
        self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
        self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
        
        
        f_res=self.freq2reg(cfg["f_res"][cfg["readout_qubit"]], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"][cfg["readout_qubit"]], gen_ch=cfg["qubit_ch"][cfg["readout_qubit"]])
        
        # add qubit and readout pulses to respective channels
        
        
        # self.add_gauss(ch=cfg["qubit_ch"][cfg["readout_qubit"]], name="qubit", sigma=cfg["sigma"][cfg["readout_qubit"]], length=cfg["sigma"][cfg["readout_qubit"]]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"][cfg["readout_qubit"]], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                          waveform="qubit")
        
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"][cfg["readout_qubit"]], name="qubit", sigma=cfg["sigma"][cfg["readout_qubit"]], length=cfg["sigma"][cfg["readout_qubit"]]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"][cfg["readout_qubit"]], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
                                     waveform="qubit")
        elif cfg['pulse_type'] == 'square':
           self.set_pulse_registers(ch=cfg["qubit_ch"][cfg["readout_qubit"]], style="const", freq=f_ge, phase=0, gain=cfg["start"], 
                                    length=cfg["sigma"][cfg["readout_qubit"]]*4)
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"][cfg["readout_qubit"]], name="qubit", sigma=cfg["sigma"][cfg["readout_qubit"]], length=cfg["sigma"][cfg["readout_qubit"]]*4,
                          alpha=cfg['alpha'][cfg["readout_qubit"]],delta=cfg['delta'][cfg["readout_qubit"]])
            self.set_pulse_registers(ch=cfg["qubit_ch"][cfg["readout_qubit"]], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
                                     waveform="qubit")
        
        # print(cfg["ro_phase"][cfg["readout_qubit"]])
        # print(cfg["ro_gain"][cfg["readout_qubit"]])
        # print(cfg["ro_length"][cfg["readout_qubit"]])
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"][cfg["readout_qubit"]], gain=cfg["ro_gain"][cfg["readout_qubit"]], 
                                 length=cfg["ro_length"][cfg["readout_qubit"]])
        
        if self.stark_shift:
            self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                      length=cfg["drive_length"])
                                     # length=self.r_wait2) #???
            self.set_pulse_registers(**self.stark_transmon)
            
            self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                      length=cfg["drive_length"])
                                     # length=self.r_wait2) #???
            self.set_pulse_registers(**self.stark_fluxonium)
        
        self.sync_all(self.us2cycles(500))

    
    def body(self):
        if self.stark_shift:
            self.pulse(ch=self.cfg["trans_stark_ch"])
            self.pulse(ch=self.cfg["fluxonium_stark_ch"])
        
        self.pulse(ch=self.cfg["qubit_ch"][self.cfg["readout_qubit"]],t=self.us2cycles(0.1))  #play probe pulse
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[self.cfg["readout_qubit"]],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        

    
    def update(self):
        self.mathi(self.q_rp, self.r_gain, self.r_gain, '+', self.cfg["step"]) # update frequency list index
        
    def acquire(self,soc, load_pulses=True, progress=False, debug=False):
        # super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug)
        super().acquire(soc, load_pulses=load_pulses, progress=progress)

        return self.collect_shots()
        
    def collect_shots(self):
        # print(self.di_buf[1])
        # print(self.dq_buf[1])
        shots_i0=self.di_buf[self.cfg["readout_qubit"]].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length'][self.cfg["readout_qubit"]]
        shots_q0=self.dq_buf[self.cfg["readout_qubit"]].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length'][self.cfg["readout_qubit"]]
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0,shots_q0#,shots_i1,shots_q1
        
    def analyze(self, shots_i, shots_q):
        plt.subplot(111, xlabel='I', ylabel='Q', title='Single Shot Histogram')
        plt.plot(shots_i[0],shots_q[0],'.',label='g')
        plt.plot(shots_i[1],shots_q[1],'.',label='e')
        plt.legend()
        plt.gca().set_aspect('equal', 'datalim')
            
