# -*- coding: utf-8 -*-
"""
Created on Fri Jan 26 14:50:08 2024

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

class QNDProgram(qk.AveragerProgram):
     def __init__(self, soccfg, cfg, active_reset = False, pumping = False):
    
        self.cfg = cfg
        
        self.pumping = pumping #  If true pi pulse f_ge and do power rabi at f_ef
        self.active_reset = active_reset
        super().__init__(soccfg, self.cfg)
        
     def initialize(self):
         cfg=self.cfg
         self.r_thresh = 6
        
         self.regwi(0,self.r_thresh,cfg["reset_threshold"])
         
         self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch         
         self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
         # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
         self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
         
         f_pump = self.freq2reg(cfg["f_pump"], gen_ch=cfg["ro_ch"], ro_ch=0)
         
         for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
             self.declare_readout(ch=ch, length=cfg["ro_length"],
                                  freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
         
         f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
         f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])


         if cfg['pulse_type'] == 'gaussian':
              self.add_gauss(ch=cfg["qubit_ch"], name="qubit2", sigma=cfg["sigma"], length=cfg["sigma"]*4)
              self.pi_ge = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                       waveform="qubit2")
              self.set_pulse_registers(**self.pi_ge)

         elif cfg['pulse_type'] == 'drag':
              self.add_DRAG(ch=cfg["qubit_ch"], name="qubit2", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                            delta=cfg['delta'],alpha=cfg['alpha'])
              self.pi_ge = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
                                       waveform="qubit2")
              self.set_pulse_registers(**self.pi_ge)
            
         self.readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                  length=cfg["ro_length"])
         self.set_pulse_registers(**self.readout)
         
         if self.pumping == True:
             self.pump_tone = dict(ch=cfg["ro_ch"], style="const", freq=f_pump, phase=0, gain=cfg["pump_gain"], 
                                       length=cfg["pump_length"])
             self.set_pulse_registers(**self.pump_tone) 
     
         
     #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
     #                                  length=cfg["cool_length"])
         
         self.sync_all(self.us2cycles(500))
     
     def body(self):
        for i in range(2):
            if self.active_reset:
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                      wait = True,
                      adc_trig_offset=self.cfg["adc_trig_offset"]
                      )
                
                self.wait_all(200) # pause until 200 clocks past the end of the readout window
                self.sync_all(self.us2cycles(self.cfg['ar_delay']))
                
                self.read(0,0,"lower",2)
                self.read(0,0,"upper",3)
                
                if i == 0:
                    self.condj(0,2,'<',self.r_thresh,'after_reset')
                elif i == 1:
                    self.condj(0,2,'>',self.r_thresh,'after_reset')
                
                self.pulse(ch=self.cfg["qubit_ch"])
                
                self.label('after_reset')
                self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
            elif self.pumping:
                self.set_pulse_registers(**self.pump_tone)
                # self.mathi(self.ro_rp, self.pump_gain, self.pump_gain2,'+',0)
                self.pulse(ch=self.cfg["ro_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(self.cfg['idle_time'])) # align channels and wait 1us
                if i == 1:
                    self.pulse(ch=self.cfg["qubit_ch"])
                    
                self.sync_all(self.us2cycles(0.05))
            
            for _ in range(2):
                self.set_pulse_registers(**self.readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                      wait = True,
                      adc_trig_offset=self.cfg["adc_trig_offset"],
                      syncdelay = self.us2cycles(self.cfg['ar_delay'])
                      )
    
                # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(self.cfg["relax_delay"])) # align channels and wait 50ns
     