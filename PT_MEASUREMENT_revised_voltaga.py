import matplotlib.pyplot as plt
from configuration3Dqubit import *
from qm.QuantumMachinesManager import QuantumMachinesManager
from qm.qua import *
from numpy.linalg import inv
from qm import SimulationConfig, LoopbackInterface
import numpy as np
import lmfit
import os
import time
from datetime import datetime
from matplotlib import gridspec


# 
def exp_decay(params, x, data):
    est = params['ofs'] + params['amplitude'] * np.exp(-x / params['tau'].value)
    return data - est

def moving_average(a, n=3) :
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n

def gaussian(params, x, data):
    return data - params['amp'] * np.exp(-.5 * ((x - params['mean']) / params['std']) ** 2)


def gaussian_sum(params, x, data):
    g1 = params['amp1'] * np.exp(-.5 * ((x - params['mean1']) / params['std1']) ** 2)
    g2 = params['amp2'] * np.exp(-.5 * ((x - params['mean2']) / params['std2']) ** 2)
    return data - (g1 + g2)


def meas_error_model(params, x1, x2, data):
    C_g = params['A_gg'] * np.exp(-.5 * ((x1 - params['mean_g']) / params['std_g']) ** 2) + params['A_eg'] * np.exp(
        -.5 * ((x1 - params['mean_e']) / params['std_e']) ** 2)
    C_e = params['A_ee'] * np.exp(-.5 * ((x2 - params['mean_e']) / params['std_e']) ** 2) + params['A_ge'] * np.exp(
        -.5 * ((x2 - params['mean_g']) / params['std_g']) ** 2)
    return data - (C_g + C_e)
cooldown_time =75000 # wait for qubit return to ground state
m_avr=1.019190454545476e-05


start_time = datetime.now()
 
n_runs =800# number of avraging steps


df_RTN = 0.23
tau_RTN = int(1/(4*df_RTN)*250)-15 #393*4
print(tau_RTN)
tau_ef=tau_RTN

with program() as T2:
    n = declare(int)
    i = declare(int)
    tau = declare(int)
    detuning = declare(fixed, value =3*4e6 * 1e-9)  # modified by Kevin
    state = declare(bool)
    tau_vec = declare_stream()
    I_res0 = declare_stream()
    Q_res0 = declare_stream()
    I_res = declare_stream()
    Q_res = declare_stream()
    I = declare(fixed)
    Q = declare(fixed)
    state_res = declare_stream()
    angle = declare(fixed)  
    

    
    # T2
    with for_(n, 0, n < n_runs, n + 1):


        with if_(AR == 1):
            active_reset(I, Q)
            align()
            wait(250, "resonator")
        with else_(): 
            wait(cooldown_time, "resonator")   
            
        align()
        play("pi_half_Q1", "qubit1")
        wait(tau_ef, "qubit1")
        frame_rotation_2pi(0.25, 'qubit1')
        play("pi_half_Q1", "qubit1")
        reset_frame("qubit1")
        align()
        measure("long_readout", "resonator", None,
                dual_demod.full("cos", "out1", "sin", "out2", I),
                dual_demod.full("minus_sin", "out1", "cos", "out2", Q))
        save(I, I_res)
        save(Q, Q_res)
        wait(250,"resonator")
      
    with stream_processing():
        
        I_res.buffer(n_runs).save_all('III')
        Q_res.buffer(n_runs).save_all('QII')


        
qmm = QuantumMachinesManager(host = "172.24.54.86", port = 80)

qm = qmm.open_qm(config)
job = qm.execute(T2)

end_time = datetime.now()
res_handles = job.result_handles
res_handles.wait_for_all_values()

end_time = datetime.now()

III = res_handles.get("III").fetch_all()['value']
QII = res_handles.get("QII").fetch_all()['value']


II=III.T
QQ=QII.T

QA=np.column_stack([II,QQ])

date = time.localtime()
fnII = os.path.join(r'C:\_Data', 'datas/%s_Q1CPMG_Data_AllT.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fnII)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fnII, QA)



U_project=(e_average-g_average) /np.abs(e_average-g_average);
ys0= (II + 1j * QQ) -g_average
ys = (np.real(ys0) * np.real(U_project)  + np.imag(ys0) * np.imag(U_project))*1e5

xs=m_avr *np.arange(0,n_runs,1)*1e3

fnII = os.path.join(r'C:\_Data', 'datas/%s_xs.txt'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fnII)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
np.savetxt(fnII, xs)
xxs=moving_average(xs,n=10)
yys=moving_average(ys,n=10)
plt.figure()
plt.legend(loc=0)
plt.plot(xs, ys, "o",markersize=4,label='raw data')
plt.plot(xxs, yys, "-", color="orange", linewidth=2,label='moving average')
plt.xlabel('Time (ms)')
plt.ylabel('Projection')
plt.legend()
plt.show()



fn = os.path.join(r'C:\_Data', 'images/%s_parity_s.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)



# # yQ1=np.linspace(np.min(QQ),np.max(QQ),np.size(QQ))
# # xQ1=np.linspace(threshold,np.max(II),np.size(II))

# plt.figure(figsize=(10, 10))

# plt.subplot(211)
# plt.plot(II, QQ,'.',alpha=1,label="I/Q")
# # plt.plot(xQ1, II/II*threshold_ef,'.',alpha=0.3,label="ef Q_threshold")
# # plt.plot(II*threshold/II, yQ1,'.',alpha=0.3,label="ge I_threshold")
# plt.legend(loc=4)
# plt.xlabel('I')
# plt.ylabel('Q')

# plt.subplot(212)
# g_hist, g_bins, patches = plt.hist(II, bins=100, alpha=.4, color='b')

    
# fn = os.path.join(r'C:\_Data', 'images/%s_IQ.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
# fdir = os.path.split(fn)[0]
# if not os.path.isdir(fdir):
#     os.makedirs(fdir)
# kwargs = dict()
# plt.savefig(fn, **kwargs)

# from scipy import signal


t = xxs*1e-3
x = np.ravel(yys/1e5)
# # x=np.ravel(Pf)
# fig, ax = plt.subplots()
# ax.plot(t, x, color='b', marker='o')
# ax.grid(color='k', alpha=0.3, linestyle=':')
# plt.show()
# # plt.close(fig)


# result = np.correlate(x, x, mode='full')

omega = np.fft.fft(x)
freq = np.fft.fftfreq(x.size, 1)
# threshold = 0
# idx = np.where(abs(omega)>threshold)[0][-1]
# max_f = abs(freq[idx])
# print(max_f)

freq, pdensity = signal.periodogram(x)

# plt.figure()
# plt.plot(freq*1/t[0], pdensity, color='r')
# plt.grid(color='k', alpha=0.3, linestyle=':')
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Sqp(1/Hz')
# plt.xscale('log')
# plt.yscale('log')
# # plt.ylim([1e-10,1e-2])
# plt.show()


xs=freq*1/t[0]
ys=pdensity

amp0 = (np.max(ys) - np.min(ys))/0.9991
fftys = np.abs(np.fft.fft(ys - np.average(ys)))
fftfs = np.fft.fftfreq(len(ys), xs[1]-xs[0])
f0 = np.abs(fftfs[np.argmax(fftys)])


# def hybrid_psw(params, x, data):
    
#     S2L = params['ofs'] +params['amplitude']*params['kappa']/((x**2*np.pi**2+params['kappa']**2))
#     est = S2L
#     return data - est

# params = lmfit.Parameters()
# params.add('ofs',value=np.average(ys),min=-1e-11)
# params.add('amplitude', value=1)
# params.add('kappa', value=120)
# result = lmfit.minimize(hybrid_psw, params, args=(xs, ys))
# lmfit.report_fit(result.params)

# F1=result.params['kappa'].value
# T1=1/F1*1e3
# T=round(T1,3)

# print('T=',T)

# plt.figure()
# plt.legend(loc=0)
# plt.plot(xs, -hybrid_psw(result.params, xs, 0),label=f'T={str(T)}ms')
# # plt.plot(xs, ys, "-o", linestyle='None',markersize=3)
# plt.plot(xs, ys, "-o",markersize=4)
# plt.xlabel('Frequency (Hz)', fontsize=14)
# plt.ylabel('Sqp(1/Hz)', fontsize=14)
# plt.ylim([1e-10,1e-1])
# plt.xscale('log')
# plt.yscale('log')
# plt.legend()
# plt.show()

    
# fn = os.path.join(r'C:\_Data', 'images/%s_fits.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
# fdir = os.path.split(fn)[0]
# if not os.path.isdir(fdir):
#     os.makedirs(fdir)
# kwargs = dict()
# plt.savefig(fn, **kwargs)