# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 15:10:21 2024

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

class SinglequbitgatefidelityProgram(qk.AveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.r_thresh = 6
        self.regwi(0,self.r_thresh,cfg["reset_threshold"])


        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.q_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch 
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        self.gate_type = cfg["gate_type"]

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
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.sync_all(self.us2cycles(1))
    
    def body(self):
        for i in range(len(self.gate_type)):
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            
            self.read(0,0,"lower",2)
            self.read(0,0,"upper",3)
            
            self.condj(0,2,'<',self.r_thresh,'after_reset%s'%i)
            self.set_pulse_registers(**self.x_pi)
            self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            self.label('after_reset%s'%i)
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            for j in range(len(self.gate_type[i])):
                if self.gate_type[i][j] == 'X':
                    self.set_pulse_registers(**self.x_pi)
                    # print(self.gate_type[i][j])
                elif self.gate_type[i][j] == 'Y':
                    self.set_pulse_registers(**self.y_pi)
                    # print(self.gate_type[i][j])

                elif self.gate_type[i][j] == 'P':
                    self.set_pulse_registers(**self.x_pi_2)
                    # print(self.gate_type[i][j])

                elif self.gate_type[i][j] == 'p':
                    self.set_pulse_registers(**self.y_pi_2)
                    # print(self.gate_type[i][j])

                elif self.gate_type[i][j] == 'I':
                    self.set_pulse_registers(**self.identity)
                    # print(self.gate_type[i][j])

                elif self.gate_type[i][j] == 'N':
                    self.set_pulse_registers(**self.m_x_pi_2)
                    # print(self.gate_type[i][j])

                elif self.gate_type[i][j] == 'n':
                    self.set_pulse_registers(**self.m_y_pi_2)
                    # print(self.gate_type[i][j])

                self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(0.01)) # align channels and wait 50ns
                
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 # t=self.us2cycles(1)+4*self.cfg["sigma_selective"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        # self.sync_all(self.us2cycles(400))

