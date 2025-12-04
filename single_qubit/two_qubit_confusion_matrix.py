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

class SSRProgram(qk.AveragerProgram):
    def __init__(self, soccfg, cfg):
    
        self.cfg = cfg
        # self.prePulse_ge = prePulse_ge
        super().__init__(soccfg, self.cfg)
    def initialize(self):        
        cfg=self.cfg
        if cfg['active_reset']:
            self.r_thresh = 6
            self.regwi(0,self.r_thresh,cfg["reset_threshold"])

        self.stark_shift_tone = cfg["stark_shift_tone"]
        
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
        self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
        # self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg["CR_drive_nqz"]) #Qubit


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
        
        f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=1) # conver f_res to dac register value
        f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
        f_ge_t=self.freq2reg(cfg["f_ge"][1], gen_ch=cfg["qubit_ch"][1])
        f_pump = self.freq2reg(cfg["f_pump"], gen_ch=cfg["ro_ch"], ro_ch=0)
        # sele_phase = self.deg2reg(cfg['sele_phase'],gen_ch=cfg['qubit_ch'][1])
        self.pump_d = self.cfg['pump_d']

        
        if self.stark_shift_tone:
            self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
            self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
            self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])

        if cfg['pulse_type'] == 'square':
            self.x_pi_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]), gain=cfg["pi_gain"][0], 
                                     length=cfg["sigma"][0]*4)
            self.set_pulse_registers(**self.x_pi_f)
            
            self.y_pi_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][0]), gain=cfg["pi_gain"][0], 
                                     length=cfg["sigma"][0]*4)
            self.set_pulse_registers(**self.y_pi_f)
            
            self.identity_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]), gain=0, 
                                     length=cfg["sigma"][0]*4)
            self.set_pulse_registers(**self.identity_f)

            self.x_pi_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]), gain=cfg["pi_gain"][1], 
                   length=cfg["sigma"][1]*4)
            self.set_pulse_registers(**self.x_pi_t)
            
            self.y_pi_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(90, gen_ch=cfg["qubit_ch"][1]), gain=cfg["pi_gain"][1], 
                               length=cfg["sigma"][1]*4)
            self.set_pulse_registers(**self.y_pi_t)
            
            self.identity_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]), gain=0, 
                                   length=cfg["sigma"][1]*4)
            self.set_pulse_registers(**self.identity_t)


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
        
            # Identity pulse (zero gain, acts as a delay placeholder)
            self.identity_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                 phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
                                 gain=0)
            self.identity_f.update(dict(waveform="qubit_f", style="arb"))
            self.set_pulse_registers(**self.identity_f)
        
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
            
            # Identity pulse (zero gain, acts as a delay placeholder)
            self.identity_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                   phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]),
                                   gain=0)
            self.identity_t.update(dict(waveform="qubit_t", style="arb"))
            self.set_pulse_registers(**self.identity_t)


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
              
              self.identity_f = dict(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, 
                                         phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
                                         gain=0)
              self.identity_f.update(dict(waveform="qubit_f", style="arb"))
              self.set_pulse_registers(**self.identity_f)
              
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
                
              self.identity_t = dict(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, 
                                       phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]),
                                       gain=0)
              self.identity_t.update(dict(waveform="qubit_t", style="arb"))
              self.set_pulse_registers(**self.identity_t)
                
            
            # self.add_gauss(ch=cfg["qubit_ch"], name="qubit", sigma=cfg["sigma"], length=cfg["sigma"]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb", freq=f_ge, phase=0, gain=cfg["pi_gain"], 
            #                          waveform="qubit")
        
        # # self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4)
        # self.add_DRAG(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4,
        #               delta = cfg["delta"][1], alpha = cfg['alpha'][1])
        # self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
        #                         phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
        #                         gain=cfg["power"], 
        #                         length=cfg['CR_pulse_length'],
        #                         waveform='qubit')
        # self.set_pulse_registers(**self.trans_probe) 
        
        # # self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4)
        # self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4,
        #               delta = cfg["delta"][1], alpha = cfg['alpha'][1])
        # self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase, gain=cfg["power_t"], 
        #                         length=cfg['CR_pulse_length'],
        #                         waveform="qubit3")
        # self.set_pulse_registers(**self.selective_d)
            
        self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                                 length=cfg["ro_length"][0])
        self.set_pulse_registers(**self.flux_readout)
        
        self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                                 length=cfg["ro_length"][1])
        self.set_pulse_registers(**self.trans_readout)
        
        if self.stark_shift_tone:             
            self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                     length=cfg["drive_length"])
                                    # length=self.r_wait2) #???
            self.set_pulse_registers(**self.stark_transmon)
           
            self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                     length=cfg["drive_length"])
                                    # length=self.r_wait2) #???
            self.set_pulse_registers(**self.stark_fluxonium)
            
        if cfg['pumping'] == True:
            self.pump_tone = dict(ch=cfg["ro_ch"], style="const", freq=f_pump, phase=0, gain=cfg["pump_gain"], 
                                      length=cfg["pump_length"])
            self.set_pulse_registers(**self.pump_tone) 

        self.sync_all(self.us2cycles(500))
    
    def body(self):
        for i in range(4):
            if self.cfg["active_reset"]:
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                      adcs=[0],
                      wait = True,
                      adc_trig_offset=self.cfg["adc_trig_offset"])
                
                self.wait_all(200) # pause until 200 clocks past the end of the readout window
                self.sync_all(self.us2cycles(self.cfg['ar_delay']))
                
                self.read(0,0,"lower",2)
                self.read(0,0,"upper",3)
                if self.cfg['left_e'] == True:
                    self.condj(0,2,'>',self.r_thresh,'after_reset%s'%i)
                else:
                    self.condj(0,2,'<',self.r_thresh,'after_reset%s'%i)
                self.set_pulse_registers(**self.x_pi_f)
                self.pulse(ch=self.cfg["qubit_ch"][0])
                self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
                
                self.label('after_reset%s'%i)
                self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
            
            if self.cfg['pumping'] == True:
                self.set_pulse_registers(**self.pump_tone)
                # self.mathi(self.ro_rp, self.pump_gain, self.pump_gain2,'+',0)
                self.pulse(ch=self.cfg["ro_ch"])  #play probe pulse
                self.sync_all(self.us2cycles(self.cfg['idle_time'])) # align channels and wait 1us
                
                if self.pump_d == 'e':
                    self.set_pulse_registers(**self.flux_pi)
                    self.pulse(ch=self.cfg["qubit_ch"][0])
                    self.sync_all(self.us2cycles(0.05))
            
            times = 0
            if self.stark_shift_tone:
                self.setup_and_pulse(**self.stark_fluxonium)
                self.setup_and_pulse(**self.stark_transmon)
                times = times + self.us2cycles(0.2)
    
            if i == 0:
                self.set_pulse_registers(**self.identity_f)
                self.set_pulse_registers(**self.identity_t)
            elif i == 2: #
                self.set_pulse_registers(**self.x_pi_f)
                self.set_pulse_registers(**self.identity_t)
            elif i == 1:
                self.set_pulse_registers(**self.identity_f)
                self.set_pulse_registers(**self.x_pi_t)
            elif i == 3:
                self.set_pulse_registers(**self.x_pi_f)
                self.set_pulse_registers(**self.x_pi_t)
    
            times = times + 4
            self.pulse(ch=self.cfg["qubit_ch"][0], t = times)  #play probe pulse
            self.pulse(ch=self.cfg["qubit_ch"][1], t = times)  #play probe pulse
            times = times + max(self.cfg["sigma"][0],self.cfg["sigma"][1]) * 4
    
            # self.sync_all(self.us2cycles(0.01))
            # self.set_pulse_registers(**self.trans_readout)
            # self.measure(pulse_ch=self.cfg["ro_ch"], 
            #      adcs=[1],
            #      adc_trig_offset=self.cfg["adc_trig_offset"],
            #      wait=True)
                 # syncdelay=self.us2cycles(self.cfg["relax_delay"]))
                 
            if not self.cfg['transmon_readout_first']:
            
                self.sync_all(self.us2cycles(0.01))
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                     adcs=[0],
                     adc_trig_offset=self.cfg["adc_trig_offset"],
                     wait=True)#,
                     # syncdelay=self.us2cycles(self.cfg["relax_delay"]))
                
                self.sync_all(self.us2cycles(0.01))
                self.set_pulse_registers(**self.trans_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                     adcs=[1],
                     adc_trig_offset=self.cfg["adc_trig_offset"],
                     wait=True,
                     syncdelay=self.us2cycles(self.cfg["relax_delay"]))
                
            else:
                self.sync_all(self.us2cycles(0.01))
                self.set_pulse_registers(**self.trans_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                     adcs=[1],
                     adc_trig_offset=self.cfg["adc_trig_offset"],
                     wait=True)
                     # syncdelay=self.us2cycles(self.cfg["relax_delay"]))
                     
                self.sync_all(self.us2cycles(0.01))
                self.set_pulse_registers(**self.flux_readout)
                self.measure(pulse_ch=self.cfg["ro_ch"], 
                     adcs=[0],
                     adc_trig_offset=self.cfg["adc_trig_offset"],
                     wait=True,
                     syncdelay=self.us2cycles(self.cfg["relax_delay"]))
                
            
    def acquire(self,soc, load_pulses=True, progress=False, debug=False):
        # super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug)
        super().acquire(soc, load_pulses=load_pulses, progress=progress)

        return self.collect_shots()
        
    def collect_shots(self):
        # print(np.shape(self.di_buf[0]))
        # print(self.dq_buf)
        if self.cfg["active_reset"]:
            shots_i0_f=self.di_buf[0][1::2].reshape((self.cfg["reps"],4))/self.cfg['ro_length'][0]
            shots_q0_f=self.dq_buf[0][1::2].reshape((self.cfg["reps"],4))/self.cfg['ro_length'][0]
            shots_i0_t=self.di_buf[1].reshape((self.cfg["reps"],4))/self.cfg['ro_length'][1]
            shots_q0_t=self.dq_buf[1].reshape((self.cfg["reps"],4))/self.cfg['ro_length'][1]
        else:
            shots_i0_f=self.di_buf[0].reshape((self.cfg["reps"],4))/self.cfg['ro_length'][0]
            shots_q0_f=self.dq_buf[0].reshape((self.cfg["reps"],4))/self.cfg['ro_length'][0]
            shots_i0_t=self.di_buf[1].reshape((self.cfg["reps"],4))/self.cfg['ro_length'][1]
            shots_q0_t=self.dq_buf[1].reshape((self.cfg["reps"],4))/self.cfg['ro_length'][1]
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0_f, shots_q0_f, shots_i0_t, shots_q0_t #,shots_i1,shots_q1
            

