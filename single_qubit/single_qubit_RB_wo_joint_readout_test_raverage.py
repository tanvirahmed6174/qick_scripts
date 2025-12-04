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

class SinglequbitgatefidelityProgram(qk.RAveragerProgram):
    def initialize(self):
        cfg=self.cfg
        if cfg['use_active_reset']:
            self.r_thresh = 6
            self.regwi(0,self.r_thresh,cfg["reset_threshold"])

        self.stark_shift_tone = cfg["stark_shift_tone"]
        self.q_rp=self.ch_page(cfg["qubit_ch"])     # get register page for qubit_ch

        
        # self.readout_num = cfg["start"]
        self.readout_num = 3
        self.regwi(self.q_rp, self.readout_num, cfg["start"])
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg['qubit_ch_nqz'])
        if self.stark_shift_tone:
            self.declare_gen(ch=cfg["trans_stark_ch"], nqz=cfg["trans_stark_ch_nqz"]) #Qubit
            self.declare_gen(ch=cfg["fluxonium_stark_ch"], nqz=cfg["fluxonium_stark_ch_nqz"]) #Qubit
        
        for ch in self.cfg['output_ch']: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"],
                                 freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        self.q_rp=self.ch_page(self.cfg["qubit_ch"])     # get register page for qubit_ch
        self.q_freq=self.sreg(cfg["qubit_ch"], "freq")   # get frequency register for qubit_ch 
        if self.stark_shift_tone:
            self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
            self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
        
        f_res=self.freq2reg(cfg["f_res"], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_ge=self.freq2reg(cfg["f_ge"], gen_ch=cfg["qubit_ch"])
        if self.stark_shift_tone:
            self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])


        self.gate_type = cfg["gate_type"]
        self.inv_gate = cfg['inv_gate']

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
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
            
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res, phase=cfg["ro_phase"], gain=cfg["ro_gain"], 
                                 length=cfg["ro_length"])
        if self.stark_shift_tone:
            for i in range(cfg["readout_num"]):
                temp_num = 0
                for j in range((i + 1) * cfg['n_seq_per_readout'] - 1):
                    temp_num += len(self.gate_type[j])
                temp_num += len(self.inv_gate[(i + 1) * cfg['n_seq_per_readout'] - 2])
                # print(temp_num)
    
                pulse_length = cfg["sigma"] * 4 * temp_num + self.us2cycles(0.3)
    
                stark_transmon = {
                    "ch": cfg["trans_stark_ch"],
                    "style": "const",
                    "freq": self.f_drive,
                    "phase": self.t_drive_phase,
                    "gain": cfg["drive_amp_trans"],
                    "length": pulse_length
                }
                setattr(self, f"stark_transmon_{i}", stark_transmon)
                self.set_pulse_registers(**stark_transmon)
    
                stark_fluxonium = {
                    "ch": cfg["fluxonium_stark_ch"],
                    "style": "const",
                    "freq": self.f_drive,
                    "phase": self.f_drive_phase,
                    "gain": cfg["drive_amp_fluxonium"],
                    "length": pulse_length
                }
                setattr(self, f"stark_fluxonium_{i}", stark_fluxonium)
                self.set_pulse_registers(**stark_fluxonium)   
        
        self.sync_all(self.us2cycles(1))
    
    def body(self):
        # for i in range(self.cfg["readout_num"]):
        # print()
        # self.memri(self.q_rp, self.rn, self.readout_num)
        # print(self.soccfg.get_mem("tproc", 0, 1))
        
        self.time = 0
        # print(self.gate_type)
        self.pulse_temp = np.concatenate((self.gate_type[:self.cfg['n_seq_per_readout']*(self.readout_num+1)-1],np.array([self.inv_gate[self.cfg['n_seq_per_readout']*(self.readout_num+1)-2]])))
        # print(len(self.pulse_temp))
        if self.cfg["use_active_reset"] == True:
            self.measure(pulse_ch=self.cfg["ro_ch"], 
                  adcs=[0],
                  wait = True,
                  adc_trig_offset=self.cfg["adc_trig_offset"])
            
            self.wait_all(200) # pause until 200 clocks past the end of the readout window
            self.sync_all(self.us2cycles(self.cfg['ar_delay']))
            
            self.read(0,0,"lower",2)
            
            self.condj(0,2,'<',self.r_thresh,'after_reset')
            
            self.set_pulse_registers(**self.x_pi)
            self.pulse(ch=self.cfg["qubit_ch"])
            self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            self.label('after_reset')
            
        if self.stark_shift_tone:
            stark_transmon = getattr(self, f"stark_transmon_{self.readout_num}")
            stark_fluxonium = getattr(self, f"stark_fluxonium_{self.readout_num}")
            # print(stark_fluxonium)
            
            self.set_pulse_registers(**stark_transmon)
            self.set_pulse_registers(**stark_fluxonium)
            self.sync_all(self.us2cycles(0.01)) # align channels and wait 50ns
            self.pulse(ch=self.cfg["fluxonium_stark_ch"],t=self.time)
            self.pulse(ch=self.cfg["trans_stark_ch"],t=self.time)
            self.time = self.time + self.us2cycles(0.1)
            
        for j in range(len(self.pulse_temp)):
            for k in range(len(self.pulse_temp[j])):
                if self.pulse_temp[j][k] == 'X':
                    self.set_pulse_registers(**self.x_pi)
                    # print(self.gate_type[j][k])
                elif self.pulse_temp[j][k] == 'Y':
                    self.set_pulse_registers(**self.y_pi)
                    # print(self.gate_type[j][k])

                elif self.pulse_temp[j][k] == 'P':
                    self.set_pulse_registers(**self.x_pi_2)
                    # print(self.gate_type[j][k])

                elif self.pulse_temp[j][k] == 'p':
                    self.set_pulse_registers(**self.y_pi_2)
                    # print(self.gate_type[j][k])

                elif self.pulse_temp[j][k] == 'I':
                    self.set_pulse_registers(**self.identity)
                    # print(self.gate_type[j][k])

                elif self.pulse_temp[j][k] == 'N':
                    self.set_pulse_registers(**self.m_x_pi_2)
                    # print(self.gate_type[j][k])

                elif self.pulse_temp[j][k] == 'n':
                    self.set_pulse_registers(**self.m_y_pi_2)
                    # print(self.gate_type[j][k])
                self.time = self.time + self.us2cycles(0.01)
                self.pulse(ch=self.cfg["qubit_ch"],t=self.time)  #play probe pulse
                self.time = self.time + self.cfg["sigma"]*4

            # self.wait_all(200)
            # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        self.sync_all(self.us2cycles(0.05))
        # self.time = self.time + self.us2cycles(0.05)
        
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=self.cfg['output_ch'],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        
        step_val = self.cfg["step"]
        self.readout_num += step_val
        # self.sync_all(self.us2cycles(400))

    def update(self):
        self.mathi(self.q_rp, self.readout_num, self.readout_num, '+', self.cfg["step"]) # update gain of the Gaussian pi pulse
        # step_val = self.cfg["step"]
        # self.readout_num += step_val
        # self.pulse_temp = np.concatenate((self.gate_type[:self.cfg['n_seq_per_readout']*(self.readout_num+1)-1],np.array([self.inv_gate[self.cfg['n_seq_per_readout']*(self.readout_num+1)-2]])))
        # print(self.pulse_temp)
        # print(self.readout_num)
        # self.memri(mem_page, reg_dest, addr)