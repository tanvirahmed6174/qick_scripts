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

class AmplitudeRabiProgram(qk.RAveragerProgram):
     def initialize(self):
         cfg=self.cfg
         self.r_thresh = 6
        
         self.regwi(0,self.r_thresh,cfg["reset_threshold"])
         
         self.qf_rp=self.ch_page(self.cfg["CR_drive_ch"])     # get register page for qubit_ch
         # self.qf_rp=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch

         # self.qt_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch
         # self.rf_gain=self.sreg(cfg["qubit_ch"][0], "gain")   # get gain register for qubit_ch    
         self.rt_gain=self.sreg(cfg["CR_drive_ch"], "gain")   # get gain register for qubit_ch    
         self.rt_gain2 = 4   
         self.safe_regwi(self.qf_rp, self.rt_gain2, cfg['start']) 
         
         self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
         # self.declare_gen(ch=cfg["ro_ch"][1], nqz=cfg['ro_ch_nqz'][1]) #Readout
         self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
         self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
         self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit


         
         for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
             self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                  freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
         
         f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
         f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value

         f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
         # f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
         f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["qubit_ch"][1])

         self.f_ef_f = self.freq2reg(cfg["f_ef"][0], gen_ch=cfg["qubit_ch"][0])


         self.reset_d = cfg['reset_d']

        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.pi2_pulse = dict(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
        #                          waveform="qubit")
        # self.set_pulse_registers(**self.pi2_pulse)
         # add qubit and readout pulses to respective channels
         if cfg['pulse_type'] == 'gaussian':
              # self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg["sigma"][1], length=cfg["sigma"][1]*4)
              # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["start"], 
              #                          waveform="qubit1")
              # self.set_pulse_registers(**self.trans_probe)
              
              self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
              self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                       waveform="qubit2")
              self.set_pulse_registers(**self.flux_pi)
              
              self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit_pi_ef", sigma=cfg["sigma_ef"][0], length=(cfg["sigma_ef"][0]*4))
              self.pi_ef_Pulse_kw = dict(ch=cfg["qubit_ch"][0], freq=self.f_ef_f, style='arb', 
                                           phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
                                           gain=cfg["pi_ef"][0], 
                                           waveform="qubit_pi_ef")
              self.set_pulse_registers(**self.pi_ef_Pulse_kw) 

         # elif cfg['pulse_type'] == 'square':
         #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
         #                          length=cfg['sigma']*4)
            
         #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]), gain=cfg["start"], 
         #                          length=cfg['sigma']*4)
         elif cfg['pulse_type'] == 'drag':
              # self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit1", sigma=cfg["sigma"][1], length=cfg["sigma"][1]*4,
              #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
              # self.trans_probe = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_t, phase=0, gain=cfg["start"], 
              #                          waveform="qubit1")
              # self.set_pulse_registers(**self.trans_probe)
              
              self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit2", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                            delta=cfg['delta'][0],alpha=cfg['alpha'][0])
              self.flux_pi = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                       waveform="qubit2")
              self.set_pulse_registers(**self.flux_pi)
              
              self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit_pi_ef", sigma=cfg["sigma_ef"][0], length=cfg["sigma_ef"][0]*4,
                            delta=cfg['delta'][1],alpha=cfg['alpha'][1])
              self.pi_ef_Pulse_kw = dict(ch=cfg["qubit_ch"][0], freq=self.f_ef_f, style='arb', 
                                           phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
                                           gain=cfg["pi_ef"][0], 
                                           waveform="qubit_pi_ef")
              self.set_pulse_registers(**self.pi_ef_Pulse_kw) 
              
              
         # self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit1", sigma=4, length=4*4)
         # self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
         #                       phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
         #                       gain=cfg["start"], 
         #                       length=cfg["sigma"][1]*4,
         #                       waveform='qubit1')
         # self.set_pulse_registers(**self.trans_probe)  
         
         self.add_DRAG(ch=cfg["CR_drive_ch"], name="qubit1", sigma=cfg["sigma"][1], length=cfg["sigma"][1]*4,
                       delta=cfg['delta'][1],alpha=cfg['alpha'][1])
         self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='arb', 
                               phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                               gain=cfg["start"], 
                               # length=cfg["sigma"][1]*4,
                               waveform='qubit1')
         self.set_pulse_registers(**self.trans_probe)  
         # self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
         #                       phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
         #                       gain=cfg["start"], 
         #                       length=cfg["sigma"][1]*4,
         #                       waveform='qubit1')
         # self.set_pulse_registers(**self.trans_probe)  
            
         self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                  length=cfg["ro_length"][0])
         self.set_pulse_registers(**self.flux_readout)
         
         self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                  length=cfg["ro_length"][1])
         self.set_pulse_registers(**self.trans_readout)
     
         
     #         self.set_pulse_registers(ch=cfg["cool_ch"], style="const", freq=0, phase=0, gain=cfg["cool_gain"], 
     #                                  length=cfg["cool_length"])
         
         self.sync_all(self.us2cycles(500))
     
     def body(self):
        self.sync_all() # align channels and wait 50ns
        self.set_pulse_registers(**self.flux_readout)
        self.measure(pulse_ch=self.cfg["ro_ch"], 
              adcs=[0],
              wait = True,
              adc_trig_offset=self.cfg["adc_trig_offset"])
        
        self.wait_all(200) # pause until 200 clocks past the end of the readout window
        self.sync_all(self.us2cycles(self.cfg['ar_delay']))
        
        self.read(0,0,"lower",2)
        self.read(0,0,"upper",3)
        if self.reset_d == 'g':
            self.condj(0,2,'>',self.r_thresh,'after_reset')
        elif self.reset_d == 'e' or self.reset_d == 'f':
            self.condj(0,2,'<',self.r_thresh,'after_reset')
        self.set_pulse_registers(**self.flux_pi)
        self.pulse(ch=self.cfg["qubit_ch"][0])
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        self.label('after_reset')
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        if self.reset_d == 'f':
            self.setup_and_pulse(**self.pi_ef_Pulse_kw)
            self.sync_all(self.us2cycles(0.05))
        
        for _ in range(1):
            self.set_pulse_registers(**self.trans_probe)
            self.mathi(self.qf_rp, self.rt_gain, self.rt_gain2, '+', 0)
            # self.pulse(ch=self.cfg["qubit_ch"][0])  #play probe pulse
            self.pulse(ch=self.cfg["CR_drive_ch"])  #play probe pulse

            # self.pulse(ch=self.cfg["qubit_ch"])
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
     
         #trigger measurement, play measurement pulse, wait for qubit to relax
        self.set_pulse_registers(**self.trans_readout)
        self.measure(pulse_ch=self.cfg["ro_ch"], 
              adcs=[1],
             #  pins = [0,1,2,3],
              adc_trig_offset=self.cfg["adc_trig_offset"],
              wait=True,
              syncdelay=self.us2cycles(self.cfg["relax_delay"]))
     
     def update(self):
         self.mathi(self.qf_rp, self.rt_gain2, self.rt_gain2, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse
