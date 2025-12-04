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

class SingleShotProgram(qk.RAveragerProgram):
    def __init__(self, soccfg, cfg, prePulse_ge=False, stark_shift=False):
    
        self.cfg = cfg
        self.prePulse_ge = prePulse_ge
        self.stark_shift = stark_shift
        super().__init__(soccfg, self.cfg)
    def initialize(self):
        cfg=self.cfg
        self.r_thresh = 6
        self.regwi(0,self.r_thresh,cfg["reset_threshold"])
        # self.regwi(0,self.r_thresh,cfg["reset_threshold"])            
   
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg['ro_ch_nqz']) #Readout
        self.declare_gen(ch=cfg["qubit_ch"][0], nqz=cfg['qubit_ch_nqz'][0])
        self.declare_gen(ch=cfg["qubit_ch"][1], nqz=cfg['qubit_ch_nqz'][1])
        self.declare_gen(ch=cfg["CR_drive_ch"], nqz=cfg['CR_drive_nqz'])

        for ch in [0,1]: #configure the readout lengths and downconversion frequencies
            self.declare_readout(ch=ch, length=cfg["ro_length"][ch],
                                 freq=cfg["f_res"][ch], gen_ch=cfg["ro_ch"])
        print(self.prePulse_ge)
        # if self.prePulse_ge:                
        #     cfg["start"]=cfg["pi_gain"]#0
        # else:
        # cfg["start"]=0   
        # cfg["step"]=cfg["pi_gain"]
        # cfg["reps"]=cfg["shots"]
        # cfg["expts"]=2
        
        self.SD_rp=self.ch_page(self.cfg["qubit_ch"][1])     # get register page for qubit_ch
        self.CR_rp=self.ch_page(self.cfg["CR_drive_ch"])     # get register page for qubit_ch

        self.SD_gain=self.sreg(cfg["qubit_ch"][1], "gain")   # get frequency register for qubit_ch    
        self.CR_gain=self.sreg(cfg["CR_drive_ch"], "gain")   # get frequency register for qubit_ch    

        self.f_drive=self.freq2reg(cfg["drive_freq"], gen_ch=cfg["trans_stark_ch"])
        self.t_drive_phase=self.deg2reg(cfg['drive_phase_trans'],gen_ch=cfg['trans_stark_ch'])
        self.f_drive_phase=self.deg2reg(cfg['drive_phase_fluxonium'],gen_ch=cfg['fluxonium_stark_ch'])
        sele_phase = self.deg2reg(self.cfg['SD_phase'],gen_ch=cfg["qubit_ch"][1])

        
        
        f_res_f=self.freq2reg(cfg["f_res"][0], gen_ch=cfg["ro_ch"], ro_ch=0) # conver f_res to dac register value
        f_res_t=self.freq2reg(cfg["f_res"][1], gen_ch=cfg["ro_ch"], ro_ch=1) # conver f_res to dac register value

        f_ge_f=self.freq2reg(cfg["f_ge"][0], gen_ch=cfg["qubit_ch"][0])
        f_ge_t=self.freq2reg(cfg["CR_freq"], gen_ch=cfg["CR_drive_ch"])

        
        # add qubit and readout pulses to respective channels
        
        
        # self.add_gauss(ch=cfg["qubit_ch"][cfg["readout_qubit"]], name="qubit", sigma=cfg["sigma"][cfg["readout_qubit"]], length=cfg["sigma"][cfg["readout_qubit"]]*4)
        # self.set_pulse_registers(ch=cfg["qubit_ch"][cfg["readout_qubit"]], style="arb", freq=f_ge, phase=0, gain=cfg["start"], 
        #                          waveform="qubit")
        
        if cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"][0], name="qubit", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                     waveform="qubit")
            # self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit2", sigma=cfg["sigma"][1], length=cfg["sigma"][1]*4)
            # self.set_pulse_registers(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=0, gain=cfg["pi_gain"][1], 
            #                          waveform="qubit2")

        elif cfg['pulse_type'] == 'square':

           self.pi_f = dict(ch=cfg["qubit_ch"][0], style="const", freq=f_ge_f, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]), gain=cfg["pi_gain"][0], 
                              length=cfg["sigma"][0]*4)
           self.set_pulse_registers(**self.pi_f)

           # self.pi_t = dict(ch=cfg["qubit_ch"][1], style="const", freq=f_ge_t, phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][1]), gain=cfg["pi_gain"][1], 
           #                    length=cfg["sigma"][1]*4)
           # self.set_pulse_registers(**self.pi_t)
           
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit", sigma=cfg["sigma"][0], length=cfg["sigma"][0]*4,
                          alpha=cfg['alpha'][0],delta=cfg['delta'][0])
            self.set_pulse_registers(ch=cfg["qubit_ch"][0], style="arb", freq=f_ge_f, phase=0, gain=cfg["pi_gain"][0], 
                                     waveform="qubit")
            # self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit2", sigma=cfg["sigma"][1], length=cfg["sigma"][1]*4,
            #               alpha=cfg['alpha'][1],delta=cfg['delta'][1])
            # self.set_pulse_registers(ch=cfg["qubit_ch"][1], style="arb", freq=f_ge_t, phase=0, gain=cfg["pi_gain"][1], 
            #                          waveform="qubit2")
        
        # print(cfg["ro_phase"][cfg["readout_qubit"]])
        # print(cfg["ro_gain"][cfg["readout_qubit"]])
        # print(cfg["ro_length"][cfg["readout_qubit"]])
        self.flux_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
                           length=cfg["ro_length"][0])
        self.set_pulse_registers(**self.flux_readout)
        # self.set_pulse_registers(ch=cfg["ro_ch"], style="const", freq=f_res_f, phase=cfg["ro_phase"][0], gain=cfg["ro_gain"][0], 
        #                          length=cfg["ro_length"][0])
        self.trans_readout = dict(ch=cfg["ro_ch"], style="const", freq=f_res_t, phase=cfg["ro_phase"][1], gain=cfg["ro_gain"][1], 
                           length=cfg["ro_length"][1])
        self.set_pulse_registers(**self.trans_readout)
        
        if self.stark_shift:
            self.stark_transmon = dict(ch=cfg["trans_stark_ch"], style="const", freq=self.f_drive, phase=self.t_drive_phase, gain=cfg["drive_amp_trans"], 
                                      length=cfg["drive_length"])
                                     # length=self.r_wait2) #???
            self.set_pulse_registers(**self.stark_transmon)
            
            self.stark_fluxonium = dict(ch=cfg["fluxonium_stark_ch"], style="const", freq=self.f_drive, phase=self.f_drive_phase, gain=cfg["drive_amp_fluxonium"], 
                                      length=cfg["drive_length"])
                                     # length=self.r_wait2) #???
            self.set_pulse_registers(**self.stark_fluxonium)
            
        if not cfg["DRAG_ramp"]:
           self.add_gauss(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True)
        else:
           self.add_DRAG(ch=cfg["CR_drive_ch"], name="qubit", sigma=4, length=4*4, even_length=True,
                      delta=cfg['delta'][1],alpha=cfg['alpha'][1])

        self.trans_probe = dict(ch=cfg["CR_drive_ch"], freq=f_ge_t, style='flat_top', 
                                phase=self.deg2reg(0, gen_ch=cfg["CR_drive_ch"]),
                                gain=cfg["CR_power"], 
                                # gain=0, 
                                length=cfg['CR_pulse_length'],
                                waveform='qubit')
        self.set_pulse_registers(**self.trans_probe)  
        
        if not cfg["DRAG_ramp"]:
           self.add_gauss(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True)
        else:
           self.add_DRAG(ch=cfg["qubit_ch"][1], name="qubit3", sigma=4, length=4*4, even_length=True,
                      delta=cfg['delta'][1],alpha=cfg['alpha'][1])
        
        self.selective_d = dict(ch=cfg["qubit_ch"][1], style="flat_top", freq=f_ge_t, phase=sele_phase,
                                gain=cfg["SD_power"], 
                                # gain=0, 
                                length=cfg['CR_pulse_length'],
                                waveform="qubit3")
        self.set_pulse_registers(**self.selective_d)
            
        
        self.sync_all(self.us2cycles(500))

    
    def body(self):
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
                self.condj(0,2,'<',self.r_thresh,'after_reset')
            else:
                self.condj(0,2,'>',self.r_thresh,'after_reset')
                
        elif self.cfg["reset_d"] == 'e':
            if self.cfg['left_e'] == False:
                self.condj(0,2,'>',self.r_thresh,'after_reset')
            else:
                self.condj(0,2,'<',self.r_thresh,'after_reset')

        self.pulse(ch=self.cfg["qubit_ch"][0])
        # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        self.label('after_reset')
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        if self.stark_shift:
            self.pulse(ch=self.cfg["trans_stark_ch"])
            self.pulse(ch=self.cfg["fluxonium_stark_ch"])
        
        # self.pulse(ch=self.cfg["qubit_ch"][self.cfg["readout_qubit"]],t=self.us2cycles(0.1))  #play probe pulse
        # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        # self.pulse(ch=self.cfg["CR_drive_ch"], t = self.us2cycles(0.1))
        # self.pulse(ch=self.cfg["qubit_ch"][1], t = self.us2cycles(0.1))

        self.sync_all(self.us2cycles(0.1))
        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.set_pulse_registers(**self.trans_readout)
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[1],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        
        
        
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
                self.condj(0,2,'<',self.r_thresh,'after_reset2')
            else:
                self.condj(0,2,'>',self.r_thresh,'after_reset2')
                
        elif self.cfg["reset_d"] == 'e':
            if self.cfg['left_e'] == False:
                self.condj(0,2,'>',self.r_thresh,'after_reset2')
            else:
                self.condj(0,2,'<',self.r_thresh,'after_reset2')

        self.pulse(ch=self.cfg["qubit_ch"][0])
        # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        self.label('after_reset2')
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        if self.stark_shift:
            self.pulse(ch=self.cfg["trans_stark_ch"])
            self.pulse(ch=self.cfg["fluxonium_stark_ch"])
        
        # self.pulse(ch=self.cfg["qubit_ch"][self.cfg["readout_qubit"]],t=self.us2cycles(0.1))  #play probe pulse
        # self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns
        
        for i in range(int(self.cfg['N'])):
            self.pulse(ch=self.cfg["CR_drive_ch"])#, t = self.us2cycles(0.1))
            self.pulse(ch=self.cfg["qubit_ch"][1])#, t = self.us2cycles(0.1))
            self.sync_all(self.us2cycles(0.02))


        # self.sync_all(self.us2cycles(0.1))
        #trigger measurement, play measurement pulse, wait for qubit to relax
        self.set_pulse_registers(**self.trans_readout)
        self.measure(pulse_ch=self.cfg["ro_ch"], 
             adcs=[1],
             adc_trig_offset=self.cfg["adc_trig_offset"],
             wait=True,
             syncdelay=self.us2cycles(self.cfg["relax_delay"]))
        

    
    # def update(self):
    #     self.mathi(self.SD_rp, self.SD_gain, self.SD_gain, '+', int(self.cfg["step"]*self.cfg["SD_power"]/self.cfg["CR_power"])) # update frequency list index
    #     self.mathi(self.CR_rp, self.CR_gain, self.CR_gain, '+', self.cfg["step"]) # update frequency list index

        
    def acquire(self,soc, load_pulses=True, progress=False, debug=False):
        # super().acquire(soc, load_pulses=load_pulses, progress=progress, debug=debug)
        super().acquire(soc, load_pulses=load_pulses, progress=progress)

        return self.collect_shots()
        
    def collect_shots(self):
        # print(self.di_buf[1])
        # print(self.dq_buf[1])
        # shots_i0=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length'][1]
        # shots_q0=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length'][1]
        shots_i0=self.di_buf[1].reshape((self.cfg["reps"],2))/self.cfg['ro_length'][1]
        shots_q0=self.dq_buf[1].reshape((self.cfg["reps"],2))/self.cfg['ro_length'][1]
        # shots_i1=self.di_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q1=self.dq_buf[1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_i0=self.di_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # shots_q0=self.dq_buf.reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['ro_length']
        # print(np.shape(self.di_buf))
        # print(self.di_buf)
        # shots_i1=[0]
        # shots_q1=[0]
        return shots_i0,shots_q0#,shots_i1,shots_q1
        
    def analyze(self, shots_i, shots_q):
        plt.subplot(111, xlabel='I', ylabel='Q', title='Single Shot Histogram')
        plt.plot(shots_i[0],shots_q[0],'.',label='g')
        plt.plot(shots_i[1],shots_q[1],'.',label='e')
        plt.legend()
        plt.gca().set_aspect('equal', 'datalim')
            
