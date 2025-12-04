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

class TestProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.q_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch 
        
        self.num = cfg["start"]
        # self.regwi(self.q_rp, self.num, cfg["start"])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # if cfg['pulse_type'] == 'square':
        #     self.x_pi = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["pi_gain"], 
        #                              length=cfg["sigma"]*4)
        #     self.set_pulse_registers(**self.x_pi)
            
        #     self.y_pi = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]), gain=cfg["pi_gain"], 
        #                              length=cfg["sigma"]*4)
        #     self.set_pulse_registers(**self.y_pi)
            
        #     self.x_pi_2 = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=int(cfg["pi_gain"]/2), 
        #                              length=cfg["sigma"]*4)
        #     self.set_pulse_registers(**self.x_pi_2)
            
        #     self.y_pi_2 = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]), gain=int(cfg["pi_gain"]/2), 
        #                              length=cfg["sigma"]*4)
        #     self.set_pulse_registers(**self.y_pi_2)
            
        #     self.identity = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=0, 
        #                              length=cfg["sigma"]*4)
        #     self.set_pulse_registers(**self.identity)
            
        #     self.m_x_pi_2 = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(180, gen_ch=cfg["qubit_ch"]), gain=int(cfg["pi_gain"]/2), 
        #                              length=cfg["sigma"]*4)
        #     self.set_pulse_registers(**self.m_x_pi_2)
            
        #     self.m_y_pi_2 = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"]), gain=int(cfg["pi_gain"]/2), 
        #                              length=cfg["sigma"]*4)
        #     self.set_pulse_registers(**self.m_y_pi_2)
            

        # else: # DRAG pulse
        # elif cfg['pulse_type'] == 'drag':
        self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], 
                      length=cfg["sigma"] * 4, delta=cfg["delta"], alpha=cfg["alpha"])
    
        # # X_pi (π rotation around X-axis)
        # self.x_pi = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
        #                  phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
        #                  gain=cfg["pi_gain"])
        # self.x_pi.update(dict(waveform="qubit", style="arb"))
        # self.set_pulse_registers(**self.x_pi)
    
        # # Y_pi (π rotation around Y-axis)
        # self.y_pi = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
        #                  phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]),
        #                  gain=cfg["pi_gain"])
        # self.y_pi.update(dict(waveform="qubit", style="arb"))
        # self.set_pulse_registers(**self.y_pi)
    
        # # X_pi/2 (π/2 rotation around X-axis)
        # self.x_pi_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
        #                    phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
        #                    gain=cfg["pi2_gain"])
        # self.x_pi_2.update(dict(waveform="qubit", style="arb"))
        # self.set_pulse_registers(**self.x_pi_2)
    
        # # Y_pi/2 (π/2 rotation around Y-axis)
        # self.y_pi_2 = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
        #                    phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"]),
        #                    gain=cfg["pi2_gain"])
        # self.y_pi_2.update(dict(waveform="qubit", style="arb"))
        # self.set_pulse_registers(**self.y_pi_2)
    
        # # Identity pulse (zero gain, acts as a delay placeholder)
        # self.identity = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, 
        #                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
        #                      gain=0)
        # self.identity.update(dict(waveform="qubit", style="arb"))
        # self.set_pulse_registers(**self.identity)
    
        # # -X_pi/2 (-π/2 rotation around X-axis, equivalent to 180° phase shift)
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
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        
        self.sync_all(self.us2cycles(1))
    
    def body(self):
        # print(self.num)
        for i in range(self.num):
            print(self.num)
            self.setup_and_pulse(**self.m_y_pi_2)

                # self.wait_all(200)
                # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
        self.sync_all(self.us2cycles(0.05))
            # self.time = self.time + self.us2cycles(0.05)
            
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=self.cfg['output_ch'],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        
        # self.measure(pulse_ch=self.cfg["ro_ch"], 
        #      adcs=self.cfg['output_ch'],
        #      adc_trig_offset=self.cfg["adc_trig_offset"],
        #      wait=True,
        #      syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        # self.sync_all(self.us2cycles(400))
        
    def update(self):
        # self.mathi(self.q_rp, self.num, self.num, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse
        step_val = self.us2cycles(self.cfg["step"])
        self.num += step_val

