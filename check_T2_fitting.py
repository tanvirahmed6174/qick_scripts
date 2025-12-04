# -*- coding: utf-8 -*-
"""
Created on Mon Mar 25 17:17:09 2024

@author: wanglab2
"""

import numpy as np
import matplotlib.pyplot as pl
import matplotlib.pyplot as plt
import lmfit
# x = np.linspace(0,150,101)

# w1 = 5.304/1000
# w2 = 153.161/1000
# tau = 39.186
# phi0 = 0
# # pl.figure()
# for phi2 in np.linspace(0,np.pi*2,31):
#     pl.figure()
#     y = (0.616*np.sin(2*np.pi *w1 * x + phi0) + 0.691*np.sin(2*np.pi*w2 * x + phi2))*np.exp(-x/tau)


#     pl.plot(x,y)
    
pl.figure()
data = np.loadtxt('C:\_Data\datas\\20240324\\225115_T2.txt')
x = data[0:len(data)//4]
y = data[len(data)*3//4:]
pl.plot(x,y)
pl.show()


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

double_freq = True
fig, (ax0, ax1) = plt.subplots(2, 1, height_ratios=[3,1])
ax0.set_title('T2')
xs = x
ys = y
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
    
    
x = np.linspace(0,150,1001)

w1 = result.params['freq'].value
w2 = result.params['freq2'].value
tau = result.params['tau'].value * 2
phi0 = 1.2#result.params['phi0'].value
amp = result.params['amp'].value
amp2 = result.params['amp'].value
phi2 = 1.8
# pl.figure()
# for phi2 in [result.params['phi2'].value]:
pl.figure()
y = (amp*np.sin(2*np.pi *w1 * x + phi0) + amp2*np.sin(2*np.pi*w2 * x + phi2))*np.exp(-x/tau)

pl.plot(x,y)

y = (2*amp*np.sin(2*np.pi *(w1+w2)/2 * x + 1.5)*np.cos(2*np.pi *(w1-w2)/2 * x + 0.3))*np.exp(-x/tau)
pl.plot(x,y)

y = (2*amp*np.sin(2*np.pi *(w1+w2)/2 * x + 1.5))*np.exp(-x/tau)
pl.plot(x,y)

y = (2*amp*np.cos(2*np.pi *(w1-w2)/2 * x + 0.3))*np.exp(-x/tau)
pl.plot(x,y)