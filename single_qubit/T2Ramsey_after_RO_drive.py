# -*- coding: utf-8 -*-
"""
Created on Mon Jan 29 14:53:10 2024

@author: wanglab2
"""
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
import os
class RamseyProgram_with_RO_drive(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        
        self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch
        # self.c_rp=self.ch_page(cfg["ro_ch"])     # get register page for ro_ch
        # self.r_wait = 1
        self.r_wait1 = 2
        self.r_phase2 = 3
        # self.r_wait2 = 1
        # self.r_wait3 = 3
        self.r_phase=self.sreg(cfg["qubit_ch"], "phase")
        # print(self.r_phase)
        # self.r_wait2=self.sreg(cfg["ro_ch"], self.us2cycles(cfg["cav_length"]))
        # self.regwi(self.q_rp, self.r_wait, self.us2cycles(cfg["start"]))
        self.regwi(self.q_rp, self.r_phase2, 0)
        # self.regwi(self.c_rp, self.r_wait3, 0)
        self.regwi(self.q_rp, self.r_wait1, self.us2cycles(1))
        # self.regwi(self.c_rp, self.r_wait2, self.us2cycles(cfg["start"]+4))
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg["ro_ch_nqz"]) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg["qubit_ch_nqz"]) #Qubit
        for ch in cfg["output_ch"]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])
        
        self.f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])

        # add qubit and readout pulses to respective channels
        # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
        #                          waveform="qubit")
        
        # if cfg['pulse_type'] == 'gaussian':
        #     self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
        #     self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
        #                              waveform="qubit")
        # elif cfg['pulse_type'] == 'square':
        #    self.set_pulse_registers(ch=cfg["qubit_ch"], style="const", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
        #                             length=cfg["sigma"]*4)
        # elif cfg['pulse_type'] == 'drag':
        #     self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4,
        #                   alpha=cfg['alpha'],delta=cfg['delta'])
        #     self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
        #                              waveform="qubit")
        
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi2_gain"], 
                                      waveform="qubit_pi2")
        elif cfg['pulse_type'] == 'square':
            # self.set_pulse_registers(ch=cfg["qubit_ch"], name="qubit_pi2", style="const", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                         length=cfg["sigma"]*4)
            
            self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, gain=cfg["pi2_gain"], 
                                      length=cfg["sigma"]*4, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]))
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit_pi2", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            self.pi_half_Pulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi2_gain"], 
                                      waveform="qubit_pi2")
        
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi_gain"], 
                                      waveform="qubit")
        
        elif cfg['pulse_type'] == 'square':
            # self.set_pulse_registers(ch=cfg["qubit_ch"], name="qubit", style="const", freq=f_ge, phase=0, gain=cfg["pi2_gain"], 
            #                         length=cfg["sigma"]*4)
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], style="const", freq=f_ge, gain=cfg["pi_gain"], 
                                      length=cfg["sigma"]*4, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]))
            
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4,
                          delta=cfg["delta"], alpha=cfg["alpha"])
            self.piPulse_eg_kw = dict(ch=cfg["qubit_ch"], freq=f_ge, style='arb', 
                                      phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"]),
                                      gain=cfg["pi_gain"], 
                                      waveform="qubit")
        
        self.ro_pulse = dict(ch=cfg["ro_ch"], style="const", freq=self.f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        self.set_pulse_registers(**self.ro_pulse)    
        self.cons_cav = dict(ch=cfg["ro_ch"], style="const", freq=self.f_res, phase=0, gain=cfg["sweep_ro"], 
                                  length=cfg["cav_length"])
                                 # length=self.r_wait2) #???
        self.set_pulse_registers(**self.cons_cav)
        
        if cfg['cancel_ro_photon']:
            self.ro_cancel_pulse = dict(ch=cfg["ro_cancel_ch"], style="const", freq=self.f_res, phase=cfg["ro_cancel_phase"], gain=cfg["ro_cancel_gain"], 
                                     length=cfg["cav_length"])
            self.set_pulse_registers(**self.ro_cancel_pulse)
        
        self.sync_all(self.us2cycles(100))

    def body(self):
        # self.cons_cav = dict(ch=cfg["ro_ch"], style="const", freq=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0), phase=cfg["ro_phase"], gain=cfg["sweep_ro"], 
        #                          # length=cfg["cavity_length"])
        #                          length=self.r_wait2) #???
        # print(self.r_wait2)
        if self.cfg['prepulse_ge']:
            self.setup_and_pulse(**self.piPulse_eg_kw)
        self.sync_all()
        self.setup_and_pulse(**self.cons_cav)
        if self.cfg['cancel_ro_photon']:
            self.pulse(ch=self.cfg["ro_cancel_ch"])
            
        self.sync_all()
        self.set_pulse_registers(**self.pi_half_Pulse_eg_kw)
        self.regwi(self.q_rp, self.r_phase, 0)
        self.pulse(ch=self.cfg["qubit_ch"])
        # self.regwi(self.c_rp, self.r_wait2, self.us2cycles(cfg["start"]+4))
        # self.mathi(self.c_rp, self.r_wait2, self.r_wait3,"+",10)
        
        # self.set_pulse_registers(ch=self.cfg["ro_ch"], style="const", freq=self.f_res, phase=self.cfg["ro_phase"], gain=self.cfg["sweep_ro"], 
        #                           length=self.r_wait2)
        self.sync_all(self.cfg['duration_time'])
        
        # self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse ? should be t = self.us2cycles(1)? Phone?okay
        self.set_pulse_registers(**self.pi_half_Pulse_eg_kw)
        self.mathi(self.q_rp, self.r_phase, self.r_phase2,"+",0)
        # self.mathi(self.c_rp, self.r_wait2, self.r_wait3,"+",0)
        # print(self.r_wait2)
        # self.sync(self.q_rp,self.r_wait)
        
        self.pulse(ch=self.cfg["qubit_ch"])#, t=self.r_wait)  #play probe pulse
        self.sync_all(self.us2cycles(10/self.cfg['kappa']/(2*np.pi)))
        # self.cons_cav = dict(ch=cfg["ro_ch"], style="const", freq=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0), phase=cfg["ro_phase"], gain=cfg["sweep_ro"], 
        #                          # length=cfg["cavity_length"])
        #                          length=self.r_wait+self.us2cycles(4)) #???

        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.set_pulse_registers(**self.ro_pulse)
        self.measure(pulse_ch=self.cfg["ro_ch"], 
              adcs=[0],
              adc_trig_offset=self.cfg["adc_trig_offset"],
              wait=True,
              syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        
    def update(self):
        # self.mathi(self.q_rp, self.r_wait, self.r_wait, '+', self.us2cycles(self.cfg["step"])) # update the time between two π/2 pulses
        self.mathi(self.q_rp, self.r_phase2, self.r_phase2, '+', self.cfg["phase_step"]) # advance the phase of the LO for the second π/2 pulse
        # self.mathi(self.c_rp, self.r_wait3, self.r_wait3, '+', self.us2cycles(self.cfg["step"]))


