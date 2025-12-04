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

class processtomographyProgram(qk.AveragerProgram):
    def __init__(self, soccfg, cfg):
    
        self.cfg = cfg
        # self.prePulse_ge = prePulse_ge
        super().__init__(soccfg, self.cfg)
    def initialize(self):
        cfg=self.cfg
        self.r_thresh = 6
        # self.regwi(0,self.r_thresh,cfg["reset_threshold"])            
   
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        # self.r_gain=self.sreg(cfg["qubit_ch"], "gain")   # get frequency register for qubit_ch    
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        
        # add qubit and readout pulses to respective channels
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                          waveform="qubit")
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        if cfg['pulse_type'] == 'square':
            self.x_pi = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["pi_gain"], 
                                     length=cfg["sigma"]*4)
            self.set_pulse_registers(**self.x_pi)
            
            self.y_pi = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]), gain=cfg["pi_gain"], 
                                     length=cfg["sigma"]*4)
            self.set_pulse_registers(**self.y_pi)
            
            self.x_pi_2 = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=int(cfg["pi_gain"]/2), 
                                     length=cfg["sigma"]*4)
            self.set_pulse_registers(**self.x_pi_2)
            
            self.y_pi_2 = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]), gain=int(cfg["pi_gain"]/2), 
                                     length=cfg["sigma"]*4)
            self.set_pulse_registers(**self.y_pi_2)
            
            self.identity = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=0, 
                                     length=cfg["sigma"]*4)
            self.set_pulse_registers(**self.identity)
            
            self.m_x_pi_2 = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(180, gen_ch=cfg["qubit_ch"]), gain=int(cfg["pi_gain"]/2), 
                                     length=cfg["sigma"]*4)
            self.set_pulse_registers(**self.m_x_pi_2)
            
            self.m_y_pi_2 = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"]), gain=int(cfg["pi_gain"]/2), 
                                     length=cfg["sigma"]*4)
            self.set_pulse_registers(**self.m_y_pi_2)
            
        # else: # DRAG pulse
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], 
                          length=cfg["sigma"] * 4, delta=cfg["delta"], alpha=cfg["alpha"])
        
            # X_pi (π rotation around X-axis)
            self.x_pi = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                             phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                             gain=cfg["pi_gain"])
            self.x_pi.update(dict(waveform="qubit", style="arb"))
            self.set_pulse_registers(**self.x_pi)
        
            # Y_pi (π rotation around Y-axis)
            self.y_pi = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                             phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]),
                             gain=cfg["pi_gain"])
            self.y_pi.update(dict(waveform="qubit", style="arb"))
            self.set_pulse_registers(**self.y_pi)
        
            # X_pi/2 (π/2 rotation around X-axis)
            self.x_pi_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                               phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                               gain=cfg["pi2_gain"])
            self.x_pi_2.update(dict(waveform="qubit", style="arb"))
            self.set_pulse_registers(**self.x_pi_2)
        
            # Y_pi/2 (π/2 rotation around Y-axis)
            self.y_pi_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                               phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]),
                               gain=cfg["pi2_gain"])
            self.y_pi_2.update(dict(waveform="qubit", style="arb"))
            self.set_pulse_registers(**self.y_pi_2)
        
            # Identity pulse (zero gain, acts as a delay placeholder)
            self.identity = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                 gain=0)
            self.identity.update(dict(waveform="qubit", style="arb"))
            self.set_pulse_registers(**self.identity)
        
            # -X_pi/2 (-π/2 rotation around X-axis, equivalent to 180° phase shift)
            self.m_x_pi_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(180, gen_ch=cfg["qubit_ch"]),
                                 gain=cfg["pi2_gain"])
            self.m_x_pi_2.update(dict(waveform="qubit", style="arb"))
            self.set_pulse_registers(**self.m_x_pi_2)
        
            # -Y_pi/2 (-π/2 rotation around Y-axis, equivalent to 270° phase shift)
            self.m_y_pi_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                 phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"]),
                                 gain=cfg["pi2_gain"])
            self.m_y_pi_2.update(dict(waveform="qubit", style="arb"))
            self.set_pulse_registers(**self.m_y_pi_2)

        # else: # gaussian pulse
        elif cfg['pulse_type'] == 'gaussian':
              self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
              self.x_pi = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"])
              self.x_pi.update(dict(waveform="qubit", style="arb"))
              self.set_pulse_registers(**self.x_pi)
              
              self.y_pi = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi_gain"])
              self.y_pi.update(dict(waveform="qubit", style="arb"))
              self.set_pulse_registers(**self.y_pi)
              
              self.x_pi_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi2_gain"])
              self.x_pi_2.update(dict(waveform="qubit", style="arb"))
              self.set_pulse_registers(**self.x_pi_2)
              
              self.y_pi_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi2_gain"])
              self.y_pi_2.update(dict(waveform="qubit", style="arb"))
              self.set_pulse_registers(**self.y_pi_2)
              
              self.identity = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                         gain=0)
              self.identity.update(dict(waveform="qubit", style="arb"))
              self.set_pulse_registers(**self.identity)
              
              self.m_x_pi_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(180, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi2_gain"])
              self.m_x_pi_2.update(dict(waveform="qubit", style="arb"))
              self.set_pulse_registers(**self.m_x_pi_2)
              
              self.m_y_pi_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
                                         phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"]),
                                         gain=cfg["pi2_gain"])
              self.m_y_pi_2.update(dict(waveform="qubit", style="arb"))
              self.set_pulse_registers(**self.m_y_pi_2)

        self.sync_all(self.us2cycles(500))
    
    def body(self):
        for k in range(4):
            for j in range(3):
                if k == 0:
                    self.setup_and_pulse(**self.identity)
                if k == 1:
                    self.setup_and_pulse(**self.x_pi)
                if k == 2:
                    self.setup_and_pulse(**self.y_pi_2)
                if k == 3:
                    self.setup_and_pulse(**self.m_x_pi_2)
                self.sync_all(self.us2cycles(0.01))
                for i in range(len(self.cfg["test_process"])):
                    # print(self.cfg["test_process"][i])
                    if self.cfg["test_process"][i] == 'X':
                        self.set_pulse_registers(**self.x_pi)
                        # print(self.gate_type[j][k])
                    elif self.cfg["test_process"][i] == 'Y':
                        self.set_pulse_registers(**self.y_pi)
                        # print(self.gate_type[j][k])
        
                    elif self.cfg["test_process"][i] == 'P':
                        self.set_pulse_registers(**self.x_pi_2)
                        # print(self.gate_type[j][k])
        
                    elif self.cfg["test_process"][i] == 'p':
                        self.set_pulse_registers(**self.y_pi_2)
                        # print(self.gate_type[j][k])
        
                    elif self.cfg["test_process"][i] == 'I':
                        self.set_pulse_registers(**self.identity)
                        # print(self.gate_type[j][k])
        
                    elif self.cfg["test_process"][i] == 'N':
                        self.set_pulse_registers(**self.m_x_pi_2)
                        # print(self.gate_type[j][k])
        
                    elif self.cfg["test_process"][i] == 'n':
                        self.set_pulse_registers(**self.m_y_pi_2)
                
                    self.sync_all(self.us2cycles(0.01))
                    self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
                    self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
                if j == 0:
                    self.setup_and_pulse(**self.identity)
                elif j == 1:
                    self.setup_and_pulse(**self.m_y_pi_2)
                elif j == 2:
                    self.setup_and_pulse(**self.x_pi_2)
                
                self.sync_all(self.us2cycles(0.01))
                #trigger measurement, play measurement pulse, wait for qubit to relax
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                     adcs=self.cfg['output_ch'],
                     adc_trig_offset=self.cfg["adc_trig_offset"],
                     wait=True,
                     syncdelay=self.us2cycles(self.cfg["relax_delay"]))
            
