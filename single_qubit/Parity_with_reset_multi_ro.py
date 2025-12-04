# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 13:52:58 2024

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

class ParityMonitorProgram(qk.RAveragerProgram):        
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch  
        
        self.r_gain2=4
        self.regwi(self.q_rp, self.r_gain2, cfg["start"])        
        if cfg['active_reset']:
            self.r_thresh = 6
            self.regwi(0,self.r_thresh,cfg["reset_threshold"])
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        for ch in [0]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        self.f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        self.add_gauss(ch=cfg["qubit_ch"], name="gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.piPulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.piPulse_kw)


        self.add_gauss(ch=cfg["qubit_ch"], name="gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.Xpi2Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.Xpi2Pulse_kw)

        self.add_gauss(ch=cfg["qubit_ch"], name="gauss4w", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        self.Ypi2Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.Ypi2Pulse_kw)        
        
        
        
        self.mYpi2Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                     phase=self.deg2reg(-90, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi2_gain"], 
                                     waveform="gauss4w")
        self.set_pulse_registers(**self.mYpi2Pulse_kw)    
        
        
        
        
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                          waveform="qubit")
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])        
        
        self.sync_all(self.us2cycles(500))
    
    def body(self):

        
        self.setup_and_pulse(**self.Xpi2Pulse_kw)
        self.sync_all(self.cfg['parity_delay'])
        self.setup_and_pulse(**self.Ypi2Pulse_kw)
        
    
        
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        if self.cfg['active_reset']:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                  )
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            # self.wait_all(200)
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
    
            
            self.condj(0,2,'<',self.r_thresh,'after_reset1')  # when the conditional statement is False, play the pulse below, otherwise skip it

            self.setup_and_pulse(**self.piPulse_kw)
            # self.sync_all(self.us2cycles(0.05))
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.label('after_reset1')  
        else:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=[0],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg['ar_delay'])
                  )
            
            
            
              
        self.setup_and_pulse(**self.Xpi2Pulse_kw)
        self.sync_all(self.cfg['parity_delay'])
        self.setup_and_pulse(**self.mYpi2Pulse_kw)
        
    
        
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        if self.cfg['active_reset']:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  adc_trig_offset=self.cfg["adc_trig_offset"],
                  )
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            # self.wait_all(200)
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
    
            
            self.condj(0,2,'<',self.r_thresh,'after_reset2')  # when the conditional statement is False, play the pulse below, otherwise skip it

            self.setup_and_pulse(**self.piPulse_kw)
            # self.sync_all(self.us2cycles(0.05))
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.label('after_reset2')  
        else:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  adc_trig_offset=self.cfg["adc_trig_offset"],
                  wait=True,
                  syncdelay=self.us2cycles(self.cfg['ar_delay'])
                  )
    def update(self):
        self.mathi(self.q_rp, self.r_gain2, self.r_gain2, '+', self.cfg["step"]) # update frequency list index
            
    def acquire(self,soc, load_pulses=True, progress=False, debug=False,readouts_per_experiment = 1):
        super().acquire(soc, load_pulses=load_pulses, progress=progress, readouts_per_experiment = readouts_per_experiment)
        return self.collect_shots()
        
    def collect_shots(self):
        # shots_i0=self.di_buf[0].reshape((self.cfg['readouts_per_experiment'],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf[0].reshape((self.cfg['readouts_per_experiment'],self.cfg["reps"]))/self.cfg['ro_length']
        shots_i0=self.di_buf[0].reshape((self.cfg["reps"], self.cfg['readouts_per_experiment']))/self.cfg['ro_length']
        shots_q0=self.dq_buf[0].reshape((self.cfg["reps"], self.cfg['readouts_per_experiment']))/self.cfg['ro_length']
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0.T,shots_q0.T