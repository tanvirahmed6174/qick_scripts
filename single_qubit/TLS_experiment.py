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

class TLS_polarization(qk.AveragerProgram):
    def initialize(self):
        cfg=self.cfg
        self.r_thresh = 6
        self.regwi(0,self.r_thresh,cfg["reset_threshold"])
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.r_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch 
        
        self.f_ge = self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        self.f_res = self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        self.n_seq = cfg["n_seq"]
        self.mini_delay = cfg["mini_delay"]
        self.micro_delay = cfg["micro_delay"]
        self.qubit_delay = cfg["qubit_delay"]

        # add qubit and readout pulses to respective channels
        # if True: #square pulse
        if cfg['pulse_type'] == 'square':
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=self.f_ge, phase=0, gain=cfg["pi_gain"], 
                                     # length=cfg["probe_length"])
                                     length=cfg["sigma"]*4)

        # else: # gaussian pulse
        elif cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=(cfg["sigma"]*4))
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=self.f_ge, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                     gain=cfg["pi_gain"], 
                                     waveform="qubit")
            
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=self.f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
                
        self.sync_all(self.us2cycles(1))
    
    def body(self):
        self.sync_all()
        for i in range(int(self.n_seq)):
            self.sync_all(self.us2cycles(self.cfg['ar_delay'])) # align channels and wait 3us
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            self.read(0,0,"lower",2)
            self.condj(0,2,'>',self.r_thresh,'after_reset1%s'%i)
            self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            self.label('after_reset1%s'%i)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True)
            
            self.sync_all(self.us2cycles(self.cfg['ar_delay'])) # align channels and wait 3us
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            self.read(0,0,"lower",2)
            self.condj(0,2,'>',self.r_thresh,'after_reset2%s'%i)
            self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            self.label('after_reset2%s'%i)
            self.sync_all(self.us2cycles(self.mini_delay))
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True)
            
            self.sync_all(self.us2cycles(self.cfg['ar_delay'])) # align channels and wait 3us
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            self.read(0,0,"lower",2)
            self.condj(0,2,'>',self.r_thresh,'after_reset3%s'%i)
            self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            self.label('after_reset3%s'%i)
            self.sync_all(self.us2cycles(self.micro_delay))
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True)
            
            self.sync_all(self.us2cycles(self.cfg['ar_delay'])) # align channels and wait 3us
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            self.read(0,0,"lower",2)
            self.condj(0,2,'>',self.r_thresh,'after_reset4%s'%i)
            self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            self.label('after_reset4%s'%i)
            self.sync_all(self.us2cycles(self.qubit_delay))
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True)
            self.sync_all(self.us2cycles(0.05))

            
        for i in range(int(self.n_seq)):
            self.sync_all(self.us2cycles(self.cfg['ar_delay'])) # align channels and wait 3us
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            self.read(0,0,"lower",2)
            self.condj(0,2,'<',self.r_thresh,'after_reset5%s'%i)
            self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            self.label('after_reset5%s'%i)
            # self.pulse(ch=self.cfg["qubit_ch"]) # Before 02/07/2024 2:43pm here we play another qubit pulse. Now we reverse the previous condition.
            self.sync_all()
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True)
            
            self.sync_all(self.us2cycles(self.cfg['ar_delay'])) # align channels and wait 3us
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            self.read(0,0,"lower",2)
            self.condj(0,2,'<',self.r_thresh,'after_reset6%s'%i)
            self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            self.label('after_reset6%s'%i)
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all()
            self.sync_all(self.us2cycles(self.mini_delay))
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True)
            
            self.sync_all(self.us2cycles(self.cfg['ar_delay'])) # align channels and wait 3us
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            self.read(0,0,"lower",2)
            self.condj(0,2,'<',self.r_thresh,'after_reset7%s'%i)
            self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            self.label('after_reset7%s'%i)
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all()
            self.sync_all(self.us2cycles(self.micro_delay))
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True)
            
            self.sync_all(self.us2cycles(self.cfg['ar_delay'])) # align channels and wait 3us
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            self.read(0,0,"lower",2)
            self.condj(0,2,'<',self.r_thresh,'after_reset8%s'%i)
            self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            self.label('after_reset8%s'%i)
            # self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all()
            self.sync_all(self.us2cycles(self.qubit_delay))
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs=self.cfg['output_ch'],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 wait=True)
            self.sync_all(self.us2cycles(0.05))

            