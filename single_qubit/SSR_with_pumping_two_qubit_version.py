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
    def __init__(self, soccfg, cfg, prePulse_ge=False):
    
        self.cfg = cfg
        self.prePulse_ge = prePulse_ge
        # self.stark_shift = stark_shift
        super().__init__(soccfg, self.cfg)
    def initialize(self):
        cfg=self.cfg
        self.r_thresh = 6
        # self.regwi(0,self.r_thresh,cfg["reset_threshold"])            
   
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                 freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
        print(self.prePulse_ge)
        
        f_pump = self.freq2reg(cfg["f_pump"], gen_ch=cfg["ro_ch"], ro_ch=0)
        # if self.prePulse_ge:                
        #     cfg["start"]=cfg["pi_gain"]#0
        # else:
        # cfg["start"]=0   
        # cfg["step"]=cfg["pi_gain"]
        # cfg["reps"]=cfg["shots"]
        # cfg["expts"]=2
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch
        self.r_gain=self.sreg(cfg["qubit_ch"][0], "gain")   # get frequency register for qubit_ch    
        
        f_res=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
        
        # add qubit and readout pulses to respective channels
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                          waveform="qubit")
        
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
                                     waveform="qubit")
        elif cfg['pulse_type'] == 'square':
           self.set_pulse_registers(ch=cfg["qubit_ch"][0], style="const", freq=f_ge, phase=0, gain=cfg["start"], 
                                    length=cfg["sigma"][0]*4)
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                          alpha=cfg['alpha'][0],delta=cfg['delta'][0])
            self.set_pulse_registers(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
                                     waveform="qubit")
        
        
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                 length=cfg["ro_length"][0])
        
        self.ro_pulse = dict(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                 length=cfg["ro_length"][0])
        self.set_pulse_registers(**self.ro_pulse)
        
        self.pump_tone = dict(ch=cfg["ro_ch"], style="const", freq=f_pump, phase=0, gain=cfg["pump_gain"], 
                                  length=cfg["pump_length"])
        self.set_pulse_registers(**self.pump_tone) 

        self.sync_all(self.us2cycles(500))
        

    
    def body(self):
        self.sync_all()
        self.set_pulse_registers(**self.pump_tone)
        # self.mathi(self.ro_rp, self.pump_gain, self.pump_gain2,'+',0)
        self.pulse(ch=self.cfg["ro_ch"])  #play probe pulse
        self.sync_all(self.us2cycles(self.cfg['idle_time'])) # align channels and wait 1us
        
        self.pulse(ch=self.cfg["qubit_ch"][0])  #play probe pulse
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

        self.set_pulse_registers(**self.ro_pulse)
        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[0],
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
        # print(self.di_buf)
        # print(self.dq_buf)
        shots_i0=self.di_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length'][0]
        shots_q0=self.dq_buf[0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length'][0]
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
            
