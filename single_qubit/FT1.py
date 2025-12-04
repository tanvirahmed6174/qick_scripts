    # -*- coding: utf-8 -*-
"""
Created on Tue Oct 15 12:17:47 2024

@author: wanglab
"""

# -*- coding: utf-8 -*-
"""
Created on Fri Sep 20 16:54:01 2024

@author: wanglab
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

class FT1Program(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        

        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
        self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch

        self.r_wait = 3
        self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))

        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch    

        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        self.f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"]) # conver f_ge to dac register value
        self.f_ef = self.freq2reg(cfg["f_ef"], gen_ch=cfg["qubit_ch"])


        
        # self.r_thresh = 6
        # self.regwi(0,self.r_thresh,cfg["reset_threshold"])

        # add qubit and readout pulses to respective channels
        # if True: #square pulse
        
        if cfg['pulse_type'] == 'square':
            # print('square pulse')
            # print(cfg["probe_length"])
            
            self.piPulse_kw = dict(ch=cfg["qubit_ch"], style="const", freq=self.f_ge, phase=0, gain=cfg["pi_gain"], 
                                     # length=cfg["probe_length"])
                                     length=cfg["sigma"]*4)
            self.set_pulse_registers(**self.piPulse_kw) 
            
            self.pi_ef_Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ef, style="const", 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_ef"], length=cfg["sigma_ef"]*4)
                                        
            self.set_pulse_registers(**self.pi_ef_Pulse_kw) 


        # else: # gaussian pulse
        elif cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=(cfg["sigma"]*4))
            
            self.piPulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"], 
                                         waveform="qubit_pi")
            self.set_pulse_registers(**self.piPulse_kw) 
            
            
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi_ef", sigma=cfg["sigma_ef"], length=(cfg["sigma_ef"]*4))
            
            self.pi_ef_Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ef, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_ef"], 
                                         waveform="qubit_pi_ef")
            self.set_pulse_registers(**self.pi_ef_Pulse_kw) 
            
            self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi2_gain"], 
                                      waveform="qubit_pi")
            self.set_pulse_registers(**self.pi_half_Pulse_eg_kw) 
            
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi", sigma=cfg["sigma"], length=(cfg["sigma"]*4),
                          alpha =cfg["alpha"], delta = cfg["delta"])
            
            self.piPulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"], 
                                         waveform="qubit_pi")
            self.set_pulse_registers(**self.piPulse_kw) 
            
            
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi_ef", sigma=cfg["sigma_ef"], length=(cfg["sigma_ef"]*4))
            
            self.pi_ef_Pulse_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ef, style='arb', 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_ef"], 
                                         waveform="qubit_pi_ef")
            self.set_pulse_registers(**self.pi_ef_Pulse_kw) 
            
            self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=self.f_ge, style='arb', 
                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi2_gain"], 
                                      waveform="qubit_pi")
            self.set_pulse_registers(**self.pi_half_Pulse_eg_kw) 
         
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        

        
        self.sync_all(self.us2cycles(1))
    
    def body(self):
        self.setup_and_pulse(**self.piPulse_kw)
        self.sync_all()
        
        # print(self.r_wait)
        self.setup_and_pulse(**self.pi_ef_Pulse_kw)
        # self.sync_all()
        
        self.sync(self.q_rp,self.r_wait)

        self.setup_and_pulse(**self.pi_half_Pulse_eg_kw)
        self.sync_all()

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=self.cfg['output_ch'],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))

        
    def update(self):
        self.mathi(self.q_rp, self.r_wait, self.r_wait, '+', self.us2cycles(self.cfg["step"])) # update frequency list index
