# -*- coding: utf-8 -*-
"""
Created on Mon Jan 29 11:00:13 2024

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
import os
# import mclient
from datetime import datetime
from single_qubit import cavity_spec            


from single_qubit import Qubit_spec
# import mclient
# yoko = mclient.instruments['yoko']

# current_list = np.linspace(0.2,3,10)

# current_list = np.linspace(-0.1275,-0.0900,51)
current_list = np.linspace(-4.5,-4.5,101)
# current_list = np.linspace(12.6,12.6,1)


# current_list = np.linspace(2,3,10)

# yoko = mclient
N_VEC = np.arange(len(current_list))
start_time = datetime.now()

AR = True
cav_spec = True
SSR_g = True
qubit_spec = True

update_qubit_freq = True
power_rabi = True

ssr = True
T1 = True

T2 = True

T2e = True

ef_spec = False
e_population = False

storage_spec = True
npts = 100
n_avg = 1000
npts_storage = 100

QD=np.zeros(npts)  # saves qubit spec data
QE=np.zeros(npts)

QF=np.zeros(npts_storage)  #saves storage spec data
QG=np.zeros(npts_storage)
fre_list=[]
T1_list = []
T2_list = []
T2e_list = []
for N in N_VEC:  
    
    readout_cfg["ro_gain"] = 10000
    # if current_list[N] < 0.65 and  current_list[N]>0.15:
    #     readout_cfg["ro_gain"] = 6000
    # if current_list[N] < 1.21 and  current_list[N]>0.71:
    #     readout_cfg["ro_gain"] = 6000
    
    yoko.do_ramp_current(current_list[N])
    time.sleep(1)
        
    fig, axes = plt.subplots(2,1)

    
    # cav_spec = True
    # voltage_list = [-30000]
    # QD=np.zeros(config['expts'])
    

    
    if cav_spec:    
        expt_cfg={"reps":20000,
                  "center":50, # Mhz 
                  
                  "span":6#Mhz
                #   "center":5000, "span":10000
                , "expts":50
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        
        config['relax_delay'] = 3
   


        fig, axes = plt.subplots(2,1)
        # for ro_gain in np.linspace(3000,8000,1):
        # for ro_gain in [3000]:
        # voltage_list = np.linspace(-30000, 0, 11)
        # voltage_list = [-30000]
        # QD=np.zeros(config['expts'])

        print('N:',N)
        # yoko.set_voltage(voltage_list[N])
        
        
        for qubit_pulse in [False]:
            fpts=expt_cfg["center"] + expt_cfg["span"]*np.linspace(-0.5, 0.5, expt_cfg["expts"])
            
            amps=[]
            phases = []
            avgi_list = []
            avgq_list = []
            for f in tqdm(fpts):
                config["frequency"]=f
            
                rspec=cavity_spec.SingleToneSpectroscopyProgram(soccfg, config,prePulse_ge=qubit_pulse)
                avgi,avgq=rspec.acquire(soc, load_pulses=True)
                amp=np.abs(avgi[0][0]+1j*avgq[0][0])
                amps.append(amp)
                avgi_list.append(avgi[0][0])
                avgq_list.append(avgq[0][0])
                
                phase = np.angle(avgi[0][0]+1j*avgq[0][0])
                phases.append(phase)
            amps=np.array(amps)
            # phases = np.array(phases)
                    
            axes[0].plot(fpts, amps,'o-', label=config['ro_gain'])
            axes[0].legend()
                        
            phases = np.unwrap(phases)
            a,b = np.polyfit(fpts, phases,1)
            
            axes[1].plot(fpts, phases - (a*fpts+b),'o-', label=config['ro_gain'])
            # axes[1].plot(fpts, phases ,'o-', label=config['ro_gain'])
            axes[1].set_xlabel("freq (MHz)")
            axes[1].legend()   
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_cavity_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            readout_cfg['f_res'] = fpts[np.argmin(amps)] + 0.1
    if SSR_g:
        from single_qubit import SSR
        
        sweep_list = np.linspace(10000, 15000,1)   
        # sweep_list = np.linspace(48.8, 52.4,1) 
        # sweep_list2 = np.linspace(48, 49.5,1) 
        sweep_list2 = np.linspace(50.5, 51.5,1)   
    
        SNR_list = []    
        Signal_list = []
        Noise_list = []
        F_list = []
        
        gamp_list = []
        
        
    
        # set_thres = False
        set_thres = True
        # from mclient import instruments
        # WindFreak =instruments['WindFreak']
        # import mclient
        # twpa_pump = mclient.instruments['twpa_pump']
        for sweep_item in sweep_list: 
            for sweep_item2 in sweep_list2: 
                expt_cfg={
                "reps":30000, "expts":1, "start": 0, "step": qubit_cfg["pi_gain"],
                
                       }
                
                # readout_cfg['ro_gain'] = 9000
                # readout_cfg['ro_gain'] = int(sweep_item)
                # readout_cfg['ro_length'] = 2000
                # readout_cfg['ro_adc_length'] = readout_cfg['ro_length']*(20/30)
                # 
               
                # config["reset_threshold"] = int(config["threshold"]*config["ro_length"])
                # twpa_pump.do_set_power(sweep_item)
                # twpa_pump.do_set_frequency(sweep_item2)
                # readout_cfg['f_res'] = sweep_item2
                # readout_cfg['f_res'] = 52
            
                
                # config['pi_gain'] =0
                config={**hw_cfg,**readout_cfg,**qubit_cfg,** cavity_cfg, **expt_cfg} #combine configs
                # config['f_ge'] = config['f_ef']
                config['relax_delay'] = 300
                # config['sigma_cav'] = 300
                # config['pi_gain_cav'] = 30000
                # config['f_01'] = 3036.72
                # config["ro_phase"] = soccfg.deg2reg(-45*180/np.pi, gen_ch=0)
                if set_thres:
                    config["ro_phase"] = 0
                print(config)
                ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True,cavity_pulse = False)
                di0, dq0= ssp.acquire(soc, load_pulses=True,progress=True)
    
                
    
                if len(sweep_list2)>2 or len(sweep_list)>2:
                    title = f'sweep 1 = {sweep_item}, sweep 2 = {sweep_item2}'
                else:
                    title = None   
                
                threshold, angle, g_rotate = hist_g(data=[di0[0], dq0[0]],  plot=True, ran=np.max(abs(di0)),
                                                    title = title, set_thres = set_thres)
                                                    # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
                
                if len(sweep_list)*len(sweep_list2)>2:                
                    plt.close('all')
    
                if set_thres is False:
                    g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
                    # e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
                    print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
                    # print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
                    
                    
                else:
                    g_average = g_rotate
                    # e_average = e_rotate    
                    print(f'g_average = {g_rotate}')
                    # print(f'e_average = {e_rotate}')
                    print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
                print('g amp :',np.abs(g_rotate))
                # print('e amp :',np.abs(e_rotate))
                # print('fidelity :', fid)
                print('angle :', angle)
                print('threshold:',threshold)
                F_list.append(fid)
                gamp_list.append(np.abs(g_rotate))
    
                if set_thres:
                    readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
                    readout_cfg["threshold"]=threshold
                    # config["threshold"]=threshold
                # if len(sweep_list) * len(sweep_list2) > 2:
                #     plt.close()   
    if qubit_spec:
        from single_qubit import active_reset_qubit_spec

        center = 345
        span = 110


        expt_cfg={"start":center-span/2, "step":span/npts, "expts":npts, "reps": 1000,
                  # "probe_length":soccfg.us2cycles(2, gen_ch=2), 
                  "rounds": 5
                 }
        
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg, **expt_cfg} #combine configs
        
        # cfg['f_res'] =fpts[np.argmin(amps)]
        cfg['sigma_selective'] = cfg['sigma']
        cfg['qubit_gain'] = int(cfg["pi_gain"])
        cfg['relax_delay'] = 3

        # cfg['relax_delay'] = 100
        print(cfg)
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        
        if AR:
            cfg["reset_threshold"] = int(cfg["threshold"]*cfg["ro_adc_length"])
            cfg['ar_delay'] = 3
            
            qspec_ge=active_reset_qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
            expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True,  )
        else:
            qspec_gey2d=Qubit_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
            expt_pts, avgi, avgq = qspec_gey2d.acquire(soc,load_pulses=True,progress=True,)
    
        
        
        qubit_spec_freq = expt_pts
        

            # amp = np.abs(avgi[0][0]+1j*avgq[0][0])
            # phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        amp=np.abs(avgi[0][0]+1j*avgq[0][0])
        phases = np.angle(avgi[0][0]+1j*avgq[0][0])
        QA= np.column_stack([expt_pts,amp,phases])
        
        QD=np.column_stack([QD,phases])
        QE=np.column_stack([QE,amp])

        fig, axes = plt.subplots(2,1)
        plt.suptitle('qubit spectroscopy')
        phase=phases
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phases,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmin( np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        print(fmax)
        
        
        # def func(x, *p):
        #     x0, sigma, bg, amp = p
        #     return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
        
        # x0 = [expt_pts[amp.argmin()], 0.5, amp.mean(), -amp.max()+amp.min()]
        # pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
        # axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        # print(pres)
        # axes[0].legend()
        
        
        # x0 = [expt_pts[phase.argmax()], 1, phase.mean(), phase.max()-phase.min()]
        # pres, pcov = sciopt.curve_fit(func, expt_pts, phases, x0)
        # axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        # #axes[1].set_xlim(3080,3105)
        # print(pres)
        # axes[1].legend()
        
        
        xs = expt_pts
        for iy, ys in enumerate([amp, phase]):
            params = lmfit.Parameters()
        
        
            if np.max(ys) + np.min(ys) < 2 * np.average(ys):
        #    if 0:
                params.add('Amp', value= -(np.max(ys)-np.min(ys)))
                params.add('freq', value=xs[np.argmin(ys)])
            else:
                
                params.add('Amp', value= (np.max(ys)-np.min(ys)))
                params.add('freq', value=xs[np.argmax(ys)])
        
            params.add('kappa', value=0.5, min = 0)#, max = 4e6)#,vary = False)
            params.add('off', value = np.average(ys))
        
                    
        #    datas = realdata[0,:]+ 1j*imagdata[0,:]    
            result = lmfit.minimize(Gaussfit, params, args=(xs,ys))
            # lmfit.report_fit(result.params)
            if result.params['freq'].stderr is not None:
                print(('fit freq: %s +/- %s  '%(result.params['freq'].value,result.params['freq'].stderr)))        
                fig.axes[iy].plot(xs, -Gaussfit(result.params, xs, 0), label='fit freq: %.3f +/- %.3f MHz '%(result.params['freq'].value,result.params['freq'].stderr))
                fig.axes[iy].legend()
            else:               
                 print(('fit freq: %s  '%(result.params['freq'].value)))               
                 fig.axes[iy].plot(xs, -Gaussfit(result.params, xs, 0), label='fit freq: %.3f MHz '%(result.params['freq'].value))
                 fig.axes[iy].legend()   
                        
            if iy == 0:
                if update_qubit_freq:
                    qubit_cfg['f_ge'] = result.params['freq'].value
                    fre_list.append(result.params['freq'].value)
        
        #    fig.axes[0].plot(-xs/1e6, ys)
            fig.axes[iy].set_xlabel('frequency (MHz)')
            # fig.axes[0].set_ylabel('Intensity (AU)')
            # fig.canvas.draw()               
                
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        # if update_qubit_freq:
            
        #     qubit_cfg['f_ge'] = result.params['freq'].value
        
        # fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_ssb.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        # fdir = os.path.split(fn1)[0]
        # if not os.path.isdir(fdir):
        #     os.makedirs(fdir)
        # kwargs = dict()
        # np.savetxt(fn1, QA)
        # fre_list.append(result.params['freq'].value)

    if power_rabi:
        from single_qubit import Active_Reset_Power_Rabi     
        from single_qubit import Power_Rabi     
        start=100
        end=32000
        npts_rabi=100
        
        expt_cfg={
                "start":start, "step":(end-start)//npts_rabi, "expts":npts_rabi, "reps": 1, 
                "rounds":n_avg*1
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # config['qubit_ch'] = config['qubit2_ch']
        # config['sigma'] = soccfg.us2cycles(0.3, gen_ch=config['qubit_ch'])
        # config['ro_gain'] = config['ro_gain']
        # config['relax_delay'] = 800
        # config['f_res'] = 8030.6
        # config['f_ge'] =4810
        
        if AR:
            config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
            config['ar_delay'] =3
            # config['f_res'] = 8030.6
            # config['f_ge'] =q_freq
            print(config)
            rabi=Active_Reset_Power_Rabi.AmplitudeRabiProgram(soccfg, config)
            x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True)
            ro_index = 1
        else:
            print(config)
            rabi=Power_Rabi.AmplitudeRabiProgram(soccfg, config)
            x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True, )
            ro_index = 0
        
        
        phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
        amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        
    
        fig, axes = plt.subplots(2,1,figsize=(7,7))
        axes[0].plot(x_pts, amp,'o-')
        axes[1].plot(x_pts, phase,'o-')
        
        xs=x_pts
        ys=amp
        # ys = phase
        # ys = avgi[0][0]
        # ys = amp
        plt.figure()
            # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
        plt.plot(xs, ys, "-o",markersize=4)
        # plt.xlabel('phase')
        plt.title('Power Rabi')
        plt.show()
        # print(result.params['period'].value//2)
        
        
        # def fit_rabi(x, *p):
        #     ofs, period, amplitude = p
        #     est = ofs + amplitude * np.cos(2*np.pi*x /period)
        #     return est
    
            
        # params = [ amp.mean(),xs[-1]/0.3, (amp.max()-amp.min())/2]
        # pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
        # plt.plot(xs, fit_rabi(xs, *pres), label='pi_amp={:.10g} , contrast ={:.10g} '.format(pres[1]/2, pres[2]*2), )
        # print(pres)
        # plt.legend()
        
        def rabi_fit(params, x, data):
            '''
        
            parameters:
               ofs
               amp
               period
            '''
        
            cosine = np.cos(2 * np.pi * x / params['period'].value)
           
            est = params['ofs'].value + params['amp'].value * cosine
            return data - est
        #
    
        if ys[np.argmin(np.abs(xs))] < np.average(ys):
            amp0 = -(np.max(ys) - np.min(ys)) / 2
        else:
            amp0 = (np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        period0 = 1 / np.abs(fftfs[np.argmax(fftys)])    
        # period0 = config['pi_gain']*2
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0)
    
        params.add('period', value=period0, min=0)
    
    
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
        result = lmfit.minimize(rabi_fit, params, args=(xs, ys))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
        # fit_amps.append(result.params['amp'].value)
        plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f'%(result.params['period'].value/2, result.params['amp'].value*2))
        plt.legend()
        # fig.axes[0].set_ylabel('Intensity [AU]')
        # fig.axes[0].set_xlabel('Time [us]')
        # fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
        
        # bla
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_power_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
        qubit_cfg['pi_gain'] = int(result.params['period'].value/2)
        qubit_cfg['pi2_gain'] = int(result.params['period'].value/4)
        
        
    if ssr:
        from single_qubit import SSR

        

        set_thres = True

        expt_cfg={
        "reps":10000, "expts":2, "start": 0, "step": qubit_cfg["pi_gain"],
        
               }
        

        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        config['relax_delay'] =400
        if set_thres:
            config["ro_phase"] = 0
        print(config)
        ssp=SSR.SingleShotProgram(soccfg, config,prePulse_ge=True)
        di0, dq0 = ssp.acquire(soc, load_pulses=True,progress=True, )

        

        
        fid, threshold, angle, g_rotate, e_rotate = hist(data=[di0[0], dq0[0], di0[1], dq0[1]],  plot=True, ran=np.max(abs(di0)),
                                            title = None,set_thres = set_thres)
                                            # title = f'pump poewer = {sweep_item}, pump_freq = {sweep_item2}')
        


        if set_thres is False:
            g_average = np.average(di0[0]) + 1j * np.average(dq0[0])
            e_average = np.average(di0[1]) + 1j * np.average(dq0[1])
            print(f'g_average = {np.average(di0[0]) + 1j * np.average(dq0[0])}')
            print(f'e_average = {np.average(di0[1]) + 1j * np.average(dq0[1])}')
            
            
        else:
            g_average = g_rotate
            e_average = e_rotate    
            print(f'g_average = {g_rotate}')
            print(f'e_average = {e_rotate}')
            print(f'"ro_phase" : {soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)}')
        print('g amp :',np.abs(g_rotate))
        print('fidelity :', fid)
        print('angle :', angle)
        print('threshold:',threshold)


        if set_thres:
            readout_cfg["ro_phase"]=soccfg.deg2reg(-angle*180/np.pi, gen_ch=0)
            readout_cfg["threshold"]=threshold
        # if len(sweep_list) * len(sweep_list2) > 2:
        #     plt.close()
                    
    
    
    if T1:
        from single_qubit import T1,T1_active_reset


    
        expt_cfg={ "start":0.01, "step":3, "expts":100, "reps": 1,
            "relax_delay":10,"rounds": n_avg
            }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
       
        
        print(config)
        
        if AR:
            config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
            config['ar_delay'] =3
            
        # cfg['ro_gain'] = 2000
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        if AR:
            t1p=T1_active_reset.T1Program(soccfg, config)
            ro_index = 1
        else:
            t1p=T1.T1Program(soccfg, config)
            ro_index = 0
            
        
        
        # t2p=T2Ramsey.RamseyProgram(soccfg, config)
        x_pts, avgi, avgq= t1p.acquire(soc, load_pulses=True,progress=True)
        phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
        amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        # xs=x_pts
        ys=proj
        if AR:
            ys = avgi[0][ro_index]
        def fit_T1(x, *p):
            ofs, tau, amplitude = p
            est = ofs + amplitude *np.exp(-x/tau)
            return est
        
        
        xs=x_pts
        # ys=proj
        
            
        params = [ys.mean(),xs[-1]/4, (ys.max()-ys.min())]
        pres, pcov = sciopt.curve_fit(fit_T1, xs, ys, params)
        # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
        print(pres)
        plt.legend()   
        
        fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
        # plt.subplot(211)
        # plt.plot(xs, -exp_decay(result.params, xs, 0), label='Fit, tau = %.03f us +/- %.03f us '%(result.params['tau'].value, result.params['tau'].stderr))
        ax0.legend(loc=0)
        ax0.plot(xs, ys, "-o",markersize=6)
        ax0.plot(xs, fit_T1(xs, *pres), label='T1={:.10g} us'.format(pres[1]))
        ax0.set_xlabel('delay (us) ')
        ax0.set_ylabel('Amps')
        ax0.set_title('T1')
        ax0.legend()

        ax1.plot(xs, ys -fit_T1(xs, *pres) , marker='s')
        
        T1_list.append(pres[1])
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_T1.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,amp, phase,proj])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_T1.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)        
    if T2:
        
        from single_qubit import T2Ramsey,T2_active_reset
        

        
        if qubit_cfg['f_ge'] <300:
            expt_cfg={"start": 0, "step": 0.2,
                   "phase_step": soccfg.deg2reg(8*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                  "expts":100,
                   "reps": 1, 
                   "rounds":n_avg
                   }
        else:
            expt_cfg={"start": 0, "step": 0.02,
                       "phase_step": soccfg.deg2reg(8*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                      "expts":100,
                       "reps": 1, 
                       "rounds":n_avg
                       }
    
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        config['relax_delay'] = 10
        # qubit_cfg['f_ge'] = config['f_ge'] +1.6
        
        AR = True
        
        print(config)
        
        if AR:
            config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
            config['ar_delay'] =3
            
        # cfg['ro_gain'] = 2000
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        if AR:
            t2p=T2_active_reset.RamseyProgram(soccfg, config)
            ro_index = 1
        else:
            t2p=T2Ramsey.RamseyProgram(soccfg, config)
            ro_index = 0
            
    
    
        # t2p=T2Ramsey.RamseyProgram(soccfg, config)
        x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
        phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
        amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        # xs=x_pts
        ys=proj
        if AR:
            ys = avgi[0][ro_index]
        
        expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
        xs = [soccfg.cycles2us(ii) for ii in expt_pts]
        xs=np.array(xs)
        
    
    
        def t2_fit(params, x, data):
            '''
            Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
        
            parameters:
               ofs
               amp
               tau
               freq
               phi0
            '''
        
            sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
            exp = np.exp(-(x / params['tau'].value))
            est = params['ofs'].value + params['amp'].value * exp * sine
            return data - est
        #
    
        def double_sin_fit(params, x, data):
        #    Double exponentially decaying sine
        #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
        
            exp1 = np.exp(-(x / params['tau'].value))
            exp2 = np.exp(-(x / params['tau2'].value))
            sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
            sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
            est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
            return data - est
    
        double_freq = False
        fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
        ax0.set_title('T2')
        fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')
    
        amp0 = (np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        print('Delta f estimate: %.03f kHz' % (f0 * 1e6))
    
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0, min=0.001)
        params.add('tau', value=xs[-1], min=0.01, max=2e5)
        params.add('freq', value=f0, min=0)
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
        if ys[0] < np.average(ys):
            params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
        else:
            params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
        result = lmfit.minimize(t2_fit, params, args=(xs, ys))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
    
        if double_freq == False:
            fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
            fig.axes[0].legend()
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [us]')
            fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
            fig.canvas.draw()
    
        if double_freq == True:
    
            residues = t2_fit(result.params, xs, ys)
            amp0 = (np.max(residues) - np.min(residues)) / 2
            fftys = np.abs(np.fft.fft(residues - np.average(residues)))
            fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
            f0 = np.abs(fftfs[np.argmax(fftys)])
            # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)
    
            params2 = lmfit.Parameters()
            params2.add('ofs', value=amp0)
            params2.add('amp', value=amp0, min=0)
            params2.add('tau', value=xs[-1], min=0.001, max=200000)
            params2.add('freq', value=f0, min=0)
            params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
            result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
            lmfit.report_fit(result.params)
    #        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
            fig.axes[1].legend()
    
            params3 = lmfit.Parameters()
            params3.add('ofs', value=params['ofs'].value)
            params3.add('amp', value=params['amp'].value, min=0, max=params['amp'].value*2)
            params3.add('tau', value=params['tau'].value, min=0.001, max=200000)
            params3.add('freq', value=params['freq'].value, min=0)#, max=2e-3)
            params3.add('phi0', value=params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
            params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
            # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
            params3.add('tau2', expr = 'tau')
            params3.add('freq2', value=result.params['freq'].value, min=0)#, max=2e-3)
            params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
    
            result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
            lmfit.report_fit(result.params)
            text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
                result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
                result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
            fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
            fig.axes[0].legend()
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [us]')
            fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
            fig.canvas.draw()
           # return params3
            print((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)
            delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
            print(2/delta_f/4*1e3)
        T2_list.append(result.params['tau'].value)
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_T2.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,amp, phase,proj])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)       
    if T2e:
       
       
        from single_qubit import T2Echo,T2echo_active_reset
        n_echo = 1
        if qubit_cfg['f_ge'] < 300:
            expt_cfg={"start": 0, "step": 0.4/(n_echo+1) ,"N_echo":n_echo,
                      "phase_step": soccfg.deg2reg(6*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                     "expts":100,
                      "reps": 1, "rounds":int(n_avg) * 2
                   }
        
        else:
            expt_cfg={"start": 0, "step": 0.05/(n_echo+1) ,"N_echo":n_echo,
                      "phase_step": soccfg.deg2reg(6*360/100,gen_ch=config['qubit_ch']), # soccfg.deg2reg(3*360/101/2, gen_ch=3)
                      "expts":100,
                      "reps": 1, "rounds":int(n_avg) * 2
                    }
        
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        # config['f_ge'] = config['f_ge']
        config['relax_delay'] = 10
        print(config)
        
        
        if AR:
            config["reset_threshold"] = int(config["threshold"]*config["ro_adc_length"])
            config['ar_delay'] =3
            
        # cfg['ro_gain'] = 2000
        # cfg['sigma'] = soccfg.us2cycles(1, gen_ch=hw_cfg['qubit_ch']),
        if AR:
            t2p=T2echo_active_reset.RamseyProgramEcho(soccfg, config)
            ro_index = 1
        else:
            t2p=T2Echo.RamseyProgramEcho(soccfg, config)
            ro_index = 0
        
        # t2p=T2Ramsey.RamseyProgram(soccfg, config)
        x_pts, avgi, avgq= t2p.acquire(soc, load_pulses=True,progress=True)
        phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg =True)
        amp = np.abs((avgi[0][ro_index]+1j*avgq[0][ro_index]))    
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        # xs=x_pts
        ys=amp
        if AR:
            ys = avgi[0][ro_index]
        expt_pts=[soccfg.us2cycles(expt_cfg["start"]) + ii*soccfg.us2cycles(expt_cfg["step"]) for ii in range(expt_cfg["expts"])]
        xs = [soccfg.cycles2us(ii) for ii in expt_pts]
        xs=np.array(xs) * (2 * config['N_echo'])
        
        def t2_fit(params, x, data):
            '''
            Exponentially decaying sine fit function: a + b * exp(-c * x) * sin(d * x + e)
        
            parameters:
               ofs
               amp
               tau
               freq
               phi0
            '''
        
            sine = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
            exp = np.exp(-(x / params['tau'].value))
            est = params['ofs'].value + params['amp'].value * exp * sine
            return data - est
        
        # def t2_fit(x, *p):
        #     ofs, tau, amplitude, freq, phi0 = p
        #     sine = np.sin(2 * np.pi * x * freq + phi0)
        #     est = ofs + amplitude *np.exp(-x/tau)*sine
        #     return est   

        def double_sin_fit(params, x, data):
        #    Double exponentially decaying sine
        #    fit function: of + a1 * exp(-tau1 * x) * sin(f1 * x + phi1) + a2 * exp(-tau2 * x) * cos(f2 * x + phi2)
        
            exp1 = np.exp(-(x / params['tau'].value))
            exp2 = np.exp(-(x / params['tau2'].value))
            sin1 = np.sin(2 * np.pi * x * params['freq'].value + params['phi0'].value)
            sin2 = np.sin(2 * np.pi * x * params['freq2'].value + params['phi2'].value)
            est = params['ofs'].value + params['amp'].value * exp1 * sin1 + params['amp2'].value * exp2 * sin2
            return data - est
    
        fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
        ax0.set_title('T2E')
        fig.axes[0].plot(xs, ys, 'ks', ms=3, linestyle='-', markerfacecolor='red')
    
        amp0 = (np.max(ys) - np.min(ys)) / 2
        fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        f0 = np.abs(fftfs[np.argmax(fftys)])
        print('Delta f estimate: %.03f kHz' % (f0 * 1e6))
    
        params = lmfit.Parameters()
        params.add('ofs', value=np.average(ys))
        params.add('amp', value=amp0, min=0.001)
        params.add('tau', value=xs[-1], min=0.01, max=2e5)
        params.add('freq', value=f0, min=0)
    #    if meas.echotype == ECHO_NONE:
    #
    #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
    #
    #    elif meas.echotype == ECHO_HAHN:
    #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
        if ys[0] < np.average(ys):
            params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)
        else:
            params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True) #Yingying changed phi0 to checking value of first point
        result = lmfit.minimize(t2_fit, params, args=(xs, ys))
    #    lmfit.report_fit(params)
    #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
        lmfit.report_fit(result.params)
        
        # if np.mean(abs(t2_fit(result.params, xs, ys))) < 0.2:
        if True:
    
            fig.axes[0].plot(xs, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value, result.params['freq'].value*1e3))
            fig.axes[0].legend()
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [us]')
            fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
            fig.canvas.draw()
    
        else:
    #         residues = t2_fit(result.params, xs, ys)
    #         amp0 = (np.max(residues) - np.min(residues)) / 2
    #         fftys = np.abs(np.fft.fft(residues - np.average(residues)))
    #         fftfs = np.fft.fftfreq(len(residues), xs[1]-xs[0])
    #         f0 = np.abs(fftfs[np.argmax(fftys)])
    #         # print 'Delta f estimate: %.03f kHz' % (f0 * 1e6)
    
    #         params2 = lmfit.Parameters()
    #         params2.add('ofs', value=amp0)
    #         params2.add('amp', value=amp0, min=0)
    #         params2.add('tau', value=xs[-1], min=0.001, max=200000)
    #         params2.add('freq', value=f0, min=0)
    #         params2.add('phi0', value=np.pi/2.0, min=-1.2*np.pi, max=1.2*np.pi)
    #         result = lmfit.minimize(t2_fit, params2, args=(xs, residues))
    #         lmfit.report_fit(result.params)
    # #        fig.axes[1].plot(xs/1e3, -t2_fit(result.params, xs, 0), label='Fit, tau=%.03f us, df=%.03f kHz'%(result.params['tau'].value/1000, result.params['freq'].value*1e6))
    #         fig.axes[1].legend()
    
            params3 = lmfit.Parameters()
            params3.add('ofs', value=result.params['ofs'].value)
            params3.add('amp', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
            params3.add('tau', value=result.params['tau'].value, min=0.001, max=200000)
            params3.add('freq', value=result.params['freq'].value, min=0)#, max=2e-3)
            params3.add('phi0', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
            params3.add('amp2', value=result.params['amp'].value, min=0, max=params['amp'].value*2)
            # params3.add('tau2', value=result.params['tau'].value, min=0.001, max=200000)
            params3.add('tau2', expr = 'tau')
            params3.add('freq2', value=result.params['freq'].value*1.1, min=0)#, max=2e-3)
            params3.add('phi2', value=result.params['phi0'].value, min=-1.2*np.pi, max=1.2*np.pi)
    
            result = lmfit.minimize(double_sin_fit, params3, args=(xs,ys))
            lmfit.report_fit(result.params)
            text = 'Fit, tau1=%.03f us, df1=%.03f kHz, amp1=%.03f \nFit, tau2=%.03f us, df2=%.03f kHz, amp2=%.03f'%(
                result.params['tau'].value, result.params['freq'].value*1e3, result.params['amp'].value, 
                result.params['tau2'].value, result.params['freq2'].value*1e3, result.params['amp2'].value)
            fig.axes[0].plot(xs, -double_sin_fit(result.params, xs, 0), label=text)
            fig.axes[0].legend()
            fig.axes[0].set_ylabel('Intensity [AU]')
            fig.axes[0].set_xlabel('Time [us]')
            fig.axes[1].plot(xs, double_sin_fit(result.params, xs, ys), marker='s')
            fig.canvas.draw()
           # return params3
            # print((result.params['freq'].value*1e3 + result.params['freq2'].value*1e3)/2)
            # delta_f = abs(result.params['freq'].value*1e3 - result.params['freq2'].value*1e3)
            # print(2/delta_f/4*1e3)
        T2e_list.append(result.params['tau'].value)
        
        
        
        # def t2_fit(x, *p):
        #     ofs, tau, amplitude, freq, phi0 = p
        #     sine = np.sin(2 * np.pi * x * freq + phi0)
        #     est = ofs + amplitude *np.exp(-x/tau)*sine
        #     return est        
        
        # amp0 = (np.max(ys) - np.min(ys)) / 2
        # fftys = np.abs(np.fft.fft(ys - np.average(ys)))
        # fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
        # f0 = np.abs(fftfs[np.argmax(fftys)])
            
        # params = [ys.mean(),xs[-1], amp0, f0, 0]
        # pres, pcov = sciopt.curve_fit(t2_fit, xs, ys, params)
        # # plt.plot(xs, fit_T1(xs, *pres), label='pi_amp={:.10g} MHz'.format(pres[1]/2))
        # print(pres)
        # plt.legend()   
        
        # fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
        # ax0.set_title('T2E, N_echo = %s'%(config['N_echo']))
        # # plt.subplot(211)
        # # plt.plot(xs, t2_fit(xs, *pres), label='T2={:.10g} us'.format(pres[1]))    
        # # plt.legend(loc=0)
        # ax0.plot(xs, ys, "-o",markersize=6)
        # ax0.plot(xs, t2_fit(xs, *pres), label='T2E={:.3g}us'.format(pres[1]))    
        # ax0.set_ylabel('amp')
        # ax0.legend()
    
        
        
        # # plt.subplot(212)
        # ax1.plot(xs, ys - t2_fit(xs, *pres) , "-",markersize=4,label='residual')
        # ax1.legend(loc=0)
        # ax1.set_xlabel('Delay(us)')
        # ax1.set_ylabel('amp')
        # plt.show()
        # T2e_list.append(pres[1])
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_T2e.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([xs,amp, phase,proj])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_T2e.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)    
        
    if ef_spec:
        from single_qubit import ef_spec
        span = 40
        center =4470#4130.9-200
        npts_efspec = 100
        
    
    
        
        expt_cfg={"start":center-span/2, "step":span/npts_efspec, "expts":npts_efspec, "reps": 1,"rounds":n_avg,
                  # "probe_length":soccfg.us2cycles(1, gen_ch=0), 
                  "qubit_gain":qubit_cfg['pi_ef']
                   # "qubit_gain":30000
                 }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        config['sigma_selective'] = int(qubit_cfg['sigma_ef'])
        # config['probe_length'] = soccfg.us2cycles(1.0, gen_ch=0)
        # config['ro_gain'] = 3000
        print(config)
        qspec_ef=ef_spec.PulseProbeSpectroscopyProgram(soccfg, config, prePulse_e=True)
        expt_pts, avgi, avgq = qspec_ef.acquire(soc,load_pulses=True,progress=True,)
        
        
        # print(config)
        fig, axes = plt.subplots(2,1)
        plt.suptitle('ef spectroscopy')
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        
        amp = np.abs(avgi[0][0]+1j*avgq[0][0])
        phase = np.angle(np.exp(1j*np.pi/2)*(avgi[0][0]+1j*avgq[0][0]), deg=True)
        
        vproj = (e_average - g_average)/np.abs(e_average - g_average)
        proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
        proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
        ys = proj
        axes[0].plot(expt_pts, ys,'o-', label='proj')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        print(fmax)
        
        
        def func(x, *p):
            x0, sigma, bg, amp = p
            return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
        
        
        if ys.mean() > 0.5 * (ys.max() + ys.min()):
            x0 = [expt_pts[ys.argmin()], 3, ys.mean(), -(ys.max()-ys.min())]
        else:   
            x0 = [expt_pts[ys.argmax()], 3, ys.mean(), (ys.max()-ys.min())]
        pres, pcov = sciopt.curve_fit(func, expt_pts, ys, x0)
        axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz\n'.format(pres[0]) + f'amp = {pres[3]}')
        print(pres)
        axes[0].legend()
        
        
        x0p = [expt_pts[phase.argmax()], 3, phase.mean(), phase.max()-amp.min()]
        pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0p)
        axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        #axes[1].set_xlim(3080,3105)
        print(pres)
        axes[1].legend()
        qubit_cfg['f_ef'] = pres[0]
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_qubit_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_qubit_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)       
    if e_population:
        from single_qubit import ef_Rabi
        start=100
        end=30000
        npts_efrabi=100
        
        expt_cfg={
                "start":start, "step":(end-start)//npts_efrabi, "expts":npts_efrabi, 
                "reps": 1,
                # "rounds":1000,
                # "reps": 1000
               }
        config={**hw_cfg,**readout_cfg,**qubit_cfg,**expt_cfg} #combine configs
        
        # config['sigma'] = soccfg.us2cycles(0.25, gen_ch=config['qubit_ch'])
        # config['ro_gain'] = config['ro_gain']
        config['relax_delay'] = 150
       #config['f_res']=8030.6
        # config['sigma_ef'] =  int(qubit_cfg['sigma'])
        # config['f_ef'] = 4464
        # config['f_probe'] = config['f_ef']
        
        print(config)
        fit_amps = []
        # prePulse_ge = 1
        # for prePulse_ge in [True]:
        for prePulse_ge in [True, False]:
            config['rounds'] = 500
            if not prePulse_ge:
                config['rounds'] = 20 * config['rounds']
            rabi=ef_Rabi.AmplitudeRabiProgram(soccfg, config, prePulse_ge=prePulse_ge, probe='ef')
            # rabi=AmplitudeRabiProgram(soccfg, config, prePulse_ge=True, probe='ef')
            x_pts, avgi, avgq  = rabi.acquire(soc,  load_pulses=True,progress=True,)
                
                
            fig, axes = plt.subplots(2,1,figsize=(7,7))
                
            phase = np.angle((avgi[0][0]+1j*avgq[0][0]), deg = True)
            amp = np.abs((avgi[0][0]+1j*avgq[0][0]))
            vproj = (e_average - g_average)/np.abs(e_average - g_average)
            proj_v = avgi[0][0]+1j*avgq[0][0] - g_average
            proj = np.real(proj_v) * np.real(vproj)  + np.imag(proj_v) * vproj.imag
                
                
            axes[0].plot(x_pts, amp,'o-')
            axes[1].plot(x_pts, phase,'o-')
            
            
            xs=x_pts
            ys=proj
                
            plt.figure()
                # plt.plot(xs, -fit_amprabi(result.params, xs, 0.0))#, label=txt)
            plt.plot(xs, ys, "-o",markersize=4)
            plt.xlabel('amplitude')
            plt.title('EF Power Rabi')
            plt.show()
            # print(result.params['period'].value//2)
            
            
            # def fit_rabi(x, *p):
            #     ofs, period, amplitude = p
            #     est = ofs + amplitude * np.cos(2*np.pi*x /period)
            #     return est
        
                
            # params = [ amp.mean(),xs[-1]/0.3, (amp.max()-amp.min())/2]
            # pres, pcov = sciopt.curve_fit(fit_rabi, xs, ys, params)
            # plt.plot(xs, fit_rabi(xs, *pres), label='pi_amp={:.10g} , contrast ={:.10g} '.format(pres[1]/2, pres[2]*2), )
            # print(pres)
            # plt.legend()
            
            def rabi_fit(params, x, data):
                '''
            
                parameters:
                   ofs
                   amp
                   period
                '''
            
                cosine = np.cos(2 * np.pi * x / params['period'].value)
               
                est = params['ofs'].value + params['amp'].value * cosine
                return data - est
            #
        
        
            amp0 = -(np.max(ys) - np.min(ys)) / 2
            fftys = np.abs(np.fft.fft(ys - np.average(ys)))
            fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
            period0 = 1 / np.abs(fftfs[np.argmax(fftys)])    
            params = lmfit.Parameters()
            params.add('ofs', value=np.average(ys))
            params.add('amp', value=amp0)
            if prePulse_ge:
                params.add('period', value=period0*1.2, min=0)
                # params.add('period', value=20000, min=0)
            else:            
                params.add('period', value=result.params['period'].value,vary = False)
                # params.add('period', value=20000, min=0)
        
        #    if meas.echotype == ECHO_NONE:
        #
        #        params.add('phi0', value=np.pi/2, min=-1.2*np.pi, max=1.2*np.pi, vary=True)  #Changed to plus sign for accommodate for amplitude RO, need a good LT solution
        #
        #    elif meas.echotype == ECHO_HAHN:
        #        params.add('phi0', value=-np.pi/2, min=-1.2*np.pi, max=1.2*np.pi) #DARIO added to fit better for echo vs plain T2
            result = lmfit.minimize(rabi_fit, params, args=(xs, ys))
        #    lmfit.report_fit(params)
        #    result2 = lmfit.minimize(t2_fit, result.params, args=(xs,ys))
            lmfit.report_fit(result.params)
            fit_amps.append(result.params['amp'].value)
            plt.plot(xs, -rabi_fit(result.params, xs, 0), label='Fit, pi_amp=%.01f, contrast=%.04f'%(result.params['period'].value/2, result.params['amp'].value*2))
            plt.legend()
            # fig.axes[0].set_ylabel('Intensity [AU]')
            # fig.axes[0].set_xlabel('Time [us]')
            # fig.axes[1].plot(xs, t2_fit(result.params, xs, ys), marker='s')
            
            date = time.localtime()
            fn = os.path.join(r'C:\_Data', 'images/%s_power_ef_rabi.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            plt.savefig(fn, **kwargs)
            
            QA = np.concatenate([expt_pts,amp, phase])
            fn1 = os.path.join(r'C:\_Data', 'datas/%s_power_ef_rabi.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
            fdir = os.path.split(fn1)[0]
            if not os.path.isdir(fdir):
                os.makedirs(fdir)
            kwargs = dict()
            np.savetxt(fn1, QA)
           
    if storage_spec:
        from single_qubit import Storage_spec

        
        span =50
        center =6172
        # center = 3090
       
        expt_cfg={"start":center-span/2, "step":span/npts_storage, "expts":npts_storage, "reps": 1000,"rounds":5,
                  # "probe_length":soccfg.us2cycles(3, gen_ch=4), 
                 }
        
        
                
        cfg={**hw_cfg,**readout_cfg,**qubit_cfg,**cavity_cfg,**expt_cfg} #combine configs

        cfg['qubit_gain'] = int(qubit_cfg['pi_gain']/2)
        cfg['pi_gain_cav'] = 6000
        cfg['sigma_cav'] = 300
        cfg['relax_delay'] = int(5) #us


        print(cfg)
        qspec_ge=Storage_spec.PulseProbeSpectroscopyProgram(soccfg, cfg)
        ro_index = 0
        
        # print(qspec_ge)
        expt_pts, avgi, avgq = qspec_ge.acquire(soc,load_pulses=True,progress=True)
        
        storage_spec_freq = expt_pts
        # print(config)
        fig, axes = plt.subplots(2,1,)#figsize=(13,13))
        plt.suptitle('cavity spectroscopy')
        #plt.plot(expt_pts, avgi[0][0],'o-', label='I')
        #plt.plot(expt_pts, avgq[0][0],'o-', label='Q')
        
        amp = np.abs(avgi[0][ro_index]+1j*avgq[0][ro_index])
        phase = np.angle((avgi[0][ro_index]+1j*avgq[0][ro_index]), deg=True)
        
        QF=np.column_stack([QF,phase])
        QG=np.column_stack([QG,amp])   
        axes[0].plot(expt_pts, amp,'o-', label='amp')
        axes[1].plot(expt_pts, phase,'o-', label='phase')
        # plt.axvline(qubit_cfg["f_ge"]);
        
        fmax = expt_pts[np.argmax( np.abs(avgi[0][0]+1j*avgq[0][0]))]
        # plt.axvline(fmax);
        # print(fmax)
        
        
        def func(x, *p):
            x0, sigma, bg, amp = p
            return bg + amp*np.exp(-(x-x0)**2/(2*sigma**2))
        
        
        if amp.mean() < 0.5*(amp.max() + amp.min()):
            x0 = [expt_pts[amp.argmax()], 0.1*10, amp.mean(), amp.max()-amp.min()]
        else:
            x0 = [expt_pts[amp.argmin()], 0.1*10, amp.mean(), -amp.max()+amp.min()]   
        pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
        axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        print(pres)
        axes[0].legend()
        
        if phase.mean() < 0.5*(phase.max() + phase.min()):
            x0 = [expt_pts[phase.argmax()], 0.1*10, phase.mean(), phase.max()-phase.min()]     
        else:
            x0 = [expt_pts[phase.argmin()], 0.1*10, phase.mean(), -phase.max()+phase.min()]      
        
        pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
        axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        #axes[1].set_xlim(3080,3105)
        print(pres)
        axes[1].legend()
        
        date = time.localtime()
        fn = os.path.join(r'C:\_Data', 'images/%s_storage_spec.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        plt.savefig(fn, **kwargs)
        
        QA = np.concatenate([expt_pts,amp, phase])
        fn1 = os.path.join(r'C:\_Data', 'datas/%s_storage_spec.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
        fdir = os.path.split(fn1)[0]
        if not os.path.isdir(fdir):
            os.makedirs(fdir)
        kwargs = dict()
        np.savetxt(fn1, QA)
        
    plt.close('all')
    
    time.sleep(5)
end_time = datetime.now()
end_time1 = datetime.now()
total_time = ((end_time1 - start_time).seconds + (end_time1 - start_time).microseconds*1e-6)/3600
print('Duration: {}'.format(end_time1 - start_time))  

N_save = len(T2e_list) 
# N_save = 9
fre_plot = np.array(fre_list)[0:N_save]
T1_plot = np.array(T1_list)[0:N_save]
T2_plot = np.array(T2_list)[0:N_save]
T2e_plot = np.array(T2e_list)[0:N_save]
Z=QD[:,1:N_save+1]  
Z2=QE[:,1:N_save + 1]  
X1=current_list[0:len(fre_plot)]

Z3=QF[:,1:N_save+1]  
Z4=QG[:,1:N_save + 1]  
# fre_plot = fre_plot[0:64]
# T1_plot = T1_plot[0:64]
# Z = Z[:,0:72]
# Z2 = Z2[:,0:72]


# X1 = np.linspace(-1,1,201)
date = time.localtime()
Data_save = current_list[0:len(T1_plot)]

if qubit_spec:
    Data_save = np.column_stack([Data_save, fre_plot]) 
else:
    Data_save = np.column_stack([Data_save, X1*0])

if T1:
    Data_save = np.column_stack([Data_save, T1_plot])
else:
    Data_save = np.column_stack([Data_save, X1*0])
    
if T2:
    Data_save = np.column_stack([Data_save, T2_plot])
else:
    Data_save = np.column_stack([Data_save, X1*0])
    
if T2e:
    Data_save = np.column_stack([Data_save, T2e_plot])
else:
    Data_save = np.column_stack([Data_save, X1*0])
            

fn1 = os.path.join(r'C:\_Data', 'datas/%s_sweep_result.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn1)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fn1, Data_save)                                                                                                           


if storage_spec:
    X=X1
    # X1 = X1[0:64]
    Y=storage_spec_freq
    # Y = Y[0:64]
    X,Y = np.meshgrid(X,Y)
      


    avrag1=np.mean(Z3,axis=0)
    avrag2=np.mean(Z4,axis=0)

    Xw,Yw = np.meshgrid(avrag1,npts)
    Z3=Z3-Xw
    # Z = Z[0:64]
    Xw,Yw = np.meshgrid(avrag2,npts)
    Z4=Z4-Xw


    plt.figure(figsize=(13,7))

    plt.subplot(211)
    plt.pcolormesh(X,Y,Z3)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    plt.subplot(212)
    plt.pcolormesh(X,Y,Z4)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    # # plt.xlabel('time (hour)')
    # plt.xlabel('Yoko voltage')
    date = time.localtime()
    fn = os.path.join(r'C:\_Data', 'images/%s_storage_spec_2d.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    plt.savefig(fn, **kwargs)    
    
    DataALL=np.column_stack([X,Y,Z3,Z4])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_2Dssb_storage.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, DataALL)

       


X=X1
# X1 = X1[0:64]
Y=qubit_spec_freq
# Y = Y[0:64]
X,Y = np.meshgrid(X,Y)
  


avrag1=np.mean(Z,axis=0)
avrag2=np.mean(Z2,axis=0)

Xw,Yw = np.meshgrid(avrag1,npts)
Z=Z-Xw
# Z = Z[0:64]
Xw,Yw = np.meshgrid(avrag2,npts)
Z2=Z2-Xw


plt.figure(figsize=(13,7))

if qubit_spec:
    plt.subplot(221) 
    # plt.pcolormesh(X,Y,Z,vmin=-0.1,vmax=0.15)
    # plt.colorbar()
    # plt.ylabel('Freqeuncy')
    # plt.xlabel('time (hour)')
    # plt.xlabel('dc offset')
    
    # plt.subplot(212)
        
    plt.pcolormesh(X,Y,Z)
    plt.colorbar()
    plt.ylabel('Freqeuncy')
    # # plt.xlabel('time (hour)')
    # plt.xlabel('Yoko voltage')
    # date = time.localtime()
    # fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    # fdir = os.path.split(fn)[0]
    # if not os.path.isdir(fdir):
    #     os.makedirs(fdir)
    # kwargs = dict()
    # plt.savefig(fn, **kwargs)    
    
    DataALL=np.column_stack([X,Y,Z,Z2])
    fn1 = os.path.join(r'C:\_Data', 'datas/%s_2Dssbc.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
    fdir = os.path.split(fn1)[0]
    if not os.path.isdir(fdir):
        os.makedirs(fdir)
    kwargs = dict()
    np.savetxt(fn1, DataALL)

    plt.subplot(222)
        
    plt.plot(X1,fre_plot,'o',markersize=4, label = 'qubit freq.')
    plt.ylabel('Freqeuncy')
    plt.legend()
    # plt.xlabel('time (hour)')
    # plt.xlabel('current')    
    # date = time.localtime()
    # fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_ssb_FIT.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
    # fdir = os.path.split(fn)[0]
    # if not os.path.isdir(fdir):
    #     os.makedirs(fdir)
    # kwargs = dict()
    # plt.savefig(fn, **kwargs)


plt.subplot(223)
    
plt.plot(X1,T1_plot,'o',markersize=4, label = 'T1')
if T2:
    plt.plot(X1,T2_plot,'o',markersize=4, label = 'T2')
if T2e:
    plt.plot(X1,T2e_plot,'o',markersize=4,  label = 'T2e')
plt.ylabel('lifetime (us)')
# plt.xlabel('time (hour)')
plt.xlabel('current (mA)')  
# plt.ylim(0,200)   
plt.legend()

plt.subplot(224)
    
plt.plot(fre_plot[:],T1_plot,'o',markersize=4, label = 'T1')
if T2:
    plt.plot(fre_plot,T2_plot,'o',markersize=4, label = 'T2')
if T2e:
    plt.plot(fre_plot[:],T2e_plot,'o',markersize=4, label = 'T2e')
plt.ylabel('lifetime (us)')
# plt.xlabel('time (hour)')
plt.xlabel('qubit frequency (MHz)')  
# plt.ylim(0,200) 
plt.legend()

date = time.localtime()
fn = os.path.join(r'C:\_Data', 'images/%s_2d_sweep_qubit_T1s.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)
         

plt.figure(figsize=(20,15))

plt.title('T1 vs frequency')
plt.xlabel('Qubit frequency (MHz)')
plt.ylabel('T1 time (us)')
plt.plot(fre_plot,T1_plot,'o',markersize = 8, label = 'T1')
# plt.ylim(0,200) 
plt.legend()
plt.show()

# yoko.do_ramp_current(0)
# yoko.set_output_state(0)
