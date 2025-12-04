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

class TwoqubitgatefidelityProgram(qk.AveragerProgram):
    def initialize(self):
        cfg=self.cfg
        if cfg['use_active_reset']:
            self.r_thresh = 6
            self.regwi(0,self.r_thresh,cfg["reset_threshold"])

        self.stark_shift_tone = cfg["stark_shift_tone"]
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
        self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])

        if self.stark_shift_tone:
            self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
            self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit
        
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                 freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])

        self.q_rp_t=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch
        self.q_rp_f=self.ch_page(self.cfg["qubit_ch"][0])     # get register page for qubit_ch
        self.q_freq_f=self.sreg(cfg["qubit_ch"][0], "freq")   # get frequency register for qubit_ch
        self.q_freq_t=self.sreg(cfg["qubit_ch"][1], "freq")   # get frequency register for qubit_ch

        if self.stark_shift_tone:
            self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
            self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
        
        f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=1) # conver f_res to dac register value
        f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
        f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
        self.gate_type = self.cfg['gate_type']
        sele_phase = self.deg2reg(self.cfg['SD_phase'],gen_ch=cfg["qubit_ch"][1])
        
        if self.stark_shift_tone:
            self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])

        # self.gate_type_t = cfg["gate_type_trans"]
        # self.inv_gate_t = cfg['inv_gate_trans']
        # self.gate_type_f = cfg["gate_type_flux"]
        # self.inv_gate_f = cfg['inv_gate_flux']

        if cfg['pulse_type'] == 'square':
            self.x_pi_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]), gain=cfg["pi_gain"][0], 
                                     length=cfg["sigma"][0]*4)
            self.set_pulse_registers(**self.x_pi_f)
            
            self.y_pi_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][0]), gain=cfg["pi_gain"][0], 
                                     length=cfg["sigma"][0]*4)
            self.set_pulse_registers(**self.y_pi_f)
            
            self.x_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]), gain=int(cfg["pi_gain"][0]/2), 
                                     length=cfg["sigma"][0]*4)
            self.set_pulse_registers(**self.x_pi_2_f)
            
            self.y_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][0]), gain=int(cfg["pi_gain"][0]/2), 
                                     length=cfg["sigma"][0]*4)
            self.set_pulse_registers(**self.y_pi_2_f)
            
            self.identity_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]), gain=0, 
                                     length=cfg["sigma"][0]*4)
            self.set_pulse_registers(**self.identity_f)
            
            self.m_x_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(180, gen_ch=cfg["qubit_ch"][0]), gain=int(cfg["pi_gain"][0]/2), 
                                     length=cfg["sigma"][0]*4)
            self.set_pulse_registers(**self.m_x_pi_2_f)
            
            self.m_y_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"][0]), gain=int(cfg["pi_gain"][0]/2), 
                                     length=cfg["sigma"][0]*4)
            self.set_pulse_registers(**self.m_y_pi_2_f)
            
            self.x_pi_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]), gain=cfg["pi_gain"][1], 
                   length=cfg["sigma"][1]*4)
            self.set_pulse_registers(**self.x_pi_t)
            
            self.y_pi_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][1]), gain=cfg["pi_gain"][1], 
                               length=cfg["sigma"][1]*4)
            self.set_pulse_registers(**self.y_pi_t)
            
            self.x_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]), gain=int(cfg["pi_gain"][1]/2), 
                                 length=cfg["sigma"][1]*4)
            self.set_pulse_registers(**self.x_pi_2_t)
            
            self.y_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][1]), gain=int(cfg["pi_gain"][1]/2), 
                                 length=cfg["sigma"][1]*4)
            self.set_pulse_registers(**self.y_pi_2_t)
            
            self.identity_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]), gain=0, 
                                   length=cfg["sigma"][1]*4)
            self.set_pulse_registers(**self.identity_t)
            
            self.m_x_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(180, gen_ch=cfg["qubit_ch"][1]), gain=int(cfg["pi_gain"][1]/2), 
                                   length=cfg["sigma"][1]*4)
            self.set_pulse_registers(**self.m_x_pi_2_t)
            
            self.m_y_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"][1]), gain=int(cfg["pi_gain"][1]/2), 
                                   length=cfg["sigma"][1]*4)
            self.set_pulse_registers(**self.m_y_pi_2_t)
            

        # else: # DRAG pulse
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit_f", sigma=cfg["sigma"][0], 
                          length=cfg["sigma"][0] * 4, delta=cfg["delta"][0], alpha=cfg["alpha"][0])
        
            # X_pi (π rotation around X-axis)
            self.x_pi_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                             phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
                             gain=cfg["pi_gain"][0])
            self.x_pi_f.update(dict(waveform="qubit_f", style="arb"))
            self.set_pulse_registers(**self.x_pi_f)
        
            # Y_pi (π rotation around Y-axis)
            self.y_pi_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                             phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][0]),
                             gain=cfg["pi_gain"][0])
            self.y_pi_f.update(dict(waveform="qubit_f", style="arb"))
            self.set_pulse_registers(**self.y_pi_f)
        
            # X_pi/2 (π/2 rotation around X-axis)
            self.x_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                               phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
                               gain=cfg["pi2_gain"][0])
            self.x_pi_2_f.update(dict(waveform="qubit_f", style="arb"))
            self.set_pulse_registers(**self.x_pi_2_f)
        
            # Y_pi/2 (π/2 rotation around Y-axis)
            self.y_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                               phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][0]),
                               gain=cfg["pi2_gain"][0])
            self.y_pi_2_f.update(dict(waveform="qubit_f", style="arb"))
            self.set_pulse_registers(**self.y_pi_2_f)
        
            # Identity pulse (zero gain, acts as a delay placeholder)
            self.identity_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                 phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
                                 gain=0)
            self.identity_f.update(dict(waveform="qubit_f", style="arb"))
            self.set_pulse_registers(**self.identity_f)
        
            # -X_pi/2 (-π/2 rotation around X-axis, equivalent to 180° phase shift)
            self.m_x_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                 phase=self.deg2reg(180, gen_ch=cfg["qubit_ch"][0]),
                                 gain=cfg["pi2_gain"][0])
            self.m_x_pi_2_f.update(dict(waveform="qubit_f", style="arb"))
            self.set_pulse_registers(**self.m_x_pi_2_f)
        
            # -Y_pi/2 (-π/2 rotation around Y-axis, equivalent to 270° phase shift)
            self.m_y_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                 phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"][0]),
                                 gain=cfg["pi2_gain"][0])
            self.m_y_pi_2_f.update(dict(waveform="qubit_f", style="arb"))
            self.set_pulse_registers(**self.m_y_pi_2_f)

            self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit_t", sigma=cfg["sigma"][1], 
                          length=cfg["sigma"][1] * 4, delta=cfg["delta"][1], alpha=cfg["alpha"][1])
            
            # X_pi (π rotation around X-axis)
            self.x_pi_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                               phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]),
                               gain=cfg["pi_gain"][1])
            self.x_pi_t.update(dict(waveform="qubit_t", style="arb"))
            self.set_pulse_registers(**self.x_pi_t)
            
            # Y_pi (π rotation around Y-axis)
            self.y_pi_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                               phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][1]),
                               gain=cfg["pi_gain"][1])
            self.y_pi_t.update(dict(waveform="qubit_t", style="arb"))
            self.set_pulse_registers(**self.y_pi_t)
            
            # X_pi/2 (π/2 rotation around X-axis)
            self.x_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                 phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]),
                                 gain=cfg["pi2_gain"][1])
            self.x_pi_2_t.update(dict(waveform="qubit_t", style="arb"))
            self.set_pulse_registers(**self.x_pi_2_t)
            
            # Y_pi/2 (π/2 rotation around Y-axis)
            self.y_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                 phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][1]),
                                 gain=cfg["pi2_gain"][1])
            self.y_pi_2_t.update(dict(waveform="qubit_t", style="arb"))
            self.set_pulse_registers(**self.y_pi_2_t)
            
            # Identity pulse (zero gain, acts as a delay placeholder)
            self.identity_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                   phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]),
                                   gain=0)
            self.identity_t.update(dict(waveform="qubit_t", style="arb"))
            self.set_pulse_registers(**self.identity_t)
            
            # -X_pi/2 (-π/2 rotation around X-axis, equivalent to 180° phase shift)
            self.m_x_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                   phase=self.deg2reg(180, gen_ch=cfg["qubit_ch"][1]),
                                   gain=cfg["pi2_gain"][1])
            self.m_x_pi_2_t.update(dict(waveform="qubit_t", style="arb"))
            self.set_pulse_registers(**self.m_x_pi_2_t)
            
            # -Y_pi/2 (-π/2 rotation around Y-axis, equivalent to 270° phase shift)
            self.m_y_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                   phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"][1]),
                                   gain=cfg["pi2_gain"][1])
            self.m_y_pi_2_t.update(dict(waveform="qubit_t", style="arb"))
            self.set_pulse_registers(**self.m_y_pi_2_t)


        # else: # gaussian pulse
        elif cfg['pulse_type'] == 'gaussian':
              self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit_f", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
              self.x_pi_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
                                         gain=cfg["pi_gain"][0])
              self.x_pi_f.update(dict(waveform="qubit_f", style="arb"))
              self.set_pulse_registers(**self.x_pi_f)
              
              self.y_pi_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                         phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][0]),
                                         gain=cfg["pi_gain"][0])
              self.y_pi_f.update(dict(waveform="qubit_f", style="arb"))
              self.set_pulse_registers(**self.y_pi_f)
              
              self.x_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
                                         gain=cfg["pi2_gain"][0])
              self.x_pi_2_f.update(dict(waveform="qubit_f", style="arb"))
              self.set_pulse_registers(**self.x_pi_2_f)
              
              self.y_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                         phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][0]),
                                         gain=cfg["pi2_gain"][0])
              self.y_pi_2_f.update(dict(waveform="qubit_f", style="arb"))
              self.set_pulse_registers(**self.y_pi_2_f)
              
              self.identity_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
                                         gain=0)
              self.identity_f.update(dict(waveform="qubit_f", style="arb"))
              self.set_pulse_registers(**self.identity_f)
              
              self.m_x_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                         phase=self.deg2reg(180, gen_ch=cfg["qubit_ch"][0]),
                                         gain=cfg["pi2_gain"][0])
              self.m_x_pi_2_f.update(dict(waveform="qubit_f", style="arb"))
              self.set_pulse_registers(**self.m_x_pi_2_f)
              
              self.m_y_pi_2_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                         phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"][0]),
                                         gain=cfg["pi2_gain"][0])
              self.m_y_pi_2_f.update(dict(waveform="qubit_f", style="arb"))
              self.set_pulse_registers(**self.m_y_pi_2_f)
              
              self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit_t", sigma=cfg["sigma"][1], length=cfg["sigma"][1]*4)

              self.x_pi_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                   phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]),
                                   gain=cfg["pi_gain"][1])
              self.x_pi_t.update(dict(waveform="qubit_t", style="arb"))
              self.set_pulse_registers(**self.x_pi_t)
                
              self.y_pi_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                   phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][1]),
                                   gain=cfg["pi_gain"][1])
              self.y_pi_t.update(dict(waveform="qubit_t", style="arb"))
              self.set_pulse_registers(**self.y_pi_t)
                
              self.x_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                     phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]),
                                     gain=cfg["pi2_gain"][1])
              self.x_pi_2_t.update(dict(waveform="qubit_t", style="arb"))
              self.set_pulse_registers(**self.x_pi_2_t)
                
              self.y_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                     phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][1]),
                                     gain=cfg["pi2_gain"][1])
              self.y_pi_2_t.update(dict(waveform="qubit_t", style="arb"))
              self.set_pulse_registers(**self.y_pi_2_t)
                
              self.identity_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                       phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]),
                                       gain=0)
              self.identity_t.update(dict(waveform="qubit_t", style="arb"))
              self.set_pulse_registers(**self.identity_t)
                
              self.m_x_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                       phase=self.deg2reg(180, gen_ch=cfg["qubit_ch"][1]),
                                       gain=cfg["pi2_gain"][1])
              self.m_x_pi_2_t.update(dict(waveform="qubit_t", style="arb"))
              self.set_pulse_registers(**self.m_x_pi_2_t)
                
              self.m_y_pi_2_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                       phase=self.deg2reg(270, gen_ch=cfg["qubit_ch"][1]),
                                       gain=cfg["pi2_gain"][1])
              self.m_y_pi_2_t.update(dict(waveform="qubit_t", style="arb"))
              self.set_pulse_registers(**self.m_y_pi_2_t)
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
            
        if not cfg["DRAG_ramp"]:
           self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True)
        else:
           self.add_DRAG(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True,
                      delta=cfg['delta'][1],alpha=cfg['alpha'][1])

        self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                gain=cfg["CR_power"], 
                                length=cfg['CR_pulse_length'],
                                waveform='qubit')
        self.set_pulse_registers(**self.trans_probe)  
        
        if not cfg["DRAG_ramp"]:
           self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True)
        else:
           self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True,
                      delta=cfg['delta'][1],alpha=cfg['alpha'][1])
        
        self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["SD_power"], 
                                length=cfg['CR_pulse_length'],
                                waveform="qubit3")
        self.set_pulse_registers(**self.selective_d)
            
        self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                 length=cfg["ro_length"][0])
        self.set_pulse_registers(**self.flux_readout)
        
        self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                 length=cfg["ro_length"][1])
        self.set_pulse_registers(**self.trans_readout)
        
        self.sync_all(self.us2cycles(500))
    
    def body(self):
        for i in range(len(self.gate_type)):
            if self.cfg['use_active_reset']:
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                      wait = True,
                      adc_trig_offset=self.cfg["adc_trig_offset"])
                
                self.wait_all(200) # pause until 200 clocks past the end of the readout window
                self.sync_all(self.us2cycles(self.cfg['ar_delay']))
                
                self.read(0,0,"lower",2)
                
                if self.cfg["reset_d"] == 'g':
                    if self.cfg['left_e'] == False:
                        self.condj(0,2,'<',self.r_thresh,'after_reset%s'%i)
                    else:
                        self.condj(0,2,'>',self.r_thresh,'after_reset%s'%i)
                        
                elif self.cfg["reset_d"] == 'e':
                    if self.cfg['left_e'] == False:
                        self.condj(0,2,'>',self.r_thresh,'after_reset%s'%i)
                    else:
                        self.condj(0,2,'<',self.r_thresh,'after_reset%s'%i)
    
                self.set_pulse_registers(**self.x_pi_f)
                self.pulse(ch=self.cfg["qubit_ch"][0])
                # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
                self.label('after_reset%s'%i)
                self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

            
            for j in range(len(self.gate_type[i])):
                # if self.gate_type[i][j] == 'X':
                #     self.set_pulse_registers(**self.x_pi)
                #     # print(self.gate_type[i][j])
                # elif self.gate_type[i][j] == 'Y':
                #     self.set_pulse_registers(**self.y_pi)
                #     # print(self.gate_type[i][j])

                # elif self.gate_type[i][j] == 'P':
                #     self.set_pulse_registers(**self.x_pi_2)
                #     # print(self.gate_type[i][j])

                # elif self.gate_type[i][j] == 'p':
                #     self.set_pulse_registers(**self.y_pi_2)
                #     # print(self.gate_type[i][j])

                # elif self.gate_type[i][j] == 'I':
                #     self.set_pulse_registers(**self.identity)
                #     # print(self.gate_type[i][j])

                # elif self.gate_type[i][j] == 'N':
                #     self.set_pulse_registers(**self.m_x_pi_2)
                #     # print(self.gate_type[i][j])

                # elif self.gate_type[i][j] == 'n':
                #     self.set_pulse_registers(**self.m_y_pi_2)
                #     # print(self.gate_type[i][j])
                # if self.gate_type[i][j] == 'C':
                self.setup_and_pulse(**self.trans_probe)
                self.setup_and_pulse(**self.selective_d)

                # if self.gate_type[i][j] == 'C':
                #     self.pulse(ch=self.cfg["CR_drive_ch"])  #play probe pulse
                #     self.pulse(ch=self.cfg["qubit_ch"][1])  #play probe pulse
                    
                self.sync_all(self.us2cycles(0.02)) # align channels and wait 50ns
            
            self.set_pulse_registers(**self.trans_readout)
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                 adcs= [1],
                 adc_trig_offset=self.cfg["adc_trig_offset"],
                 # t=self.us2cycles(1)+4*self.cfg["sigma_selective"],
                 wait=True,
                 syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        # self.sync_all(self.us2cycles(400))

