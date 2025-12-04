# -*- coding: utf-8 -*-
"""
Created on Tue Sep 19 14:50:04 2023

@author: wanglab2
"""
import numpy as np
import matplotlib.pyplot as pl
import matplotlib.pyplot as plt
from scipy import signal
import lmfit


def autocorr(x,lags):
    '''manualy compute, non partial'''

    mean=np.mean(x)
    var=np.var(x)
    xp=x-mean
    corr=[1. if l==0 else np.sum(xp[l:]*xp[:-l])/len(x)/var for l in lags]

    return np.array(corr)


def possibility_of_stay(x,lags): #x should be only 1 and 0
    '''manualy compute, non partial'''

    mean=np.mean(x)
    var=np.sum(x**2)/len(x)
    xp=x
    corr=[1. if l==0 else np.sum(xp[l:]*xp[:-l])/len(x)/var for l in lags]

    return np.array(corr)

def exp_decay(params, x, data):
    est = params['ofs'] + params['amplitude'] * np.exp(-x / params['tau'].value)
    return data - est

def moving_average(a, n=3) :
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n



data = np.loadtxt(r'C:/_Data/datas/20240123/151229_parity_multi_ro_0.txt')
length = len(data)
xs = data[:length//4]
proj = data[length//4*1:length//4*2]
proj_m = data[length//4*2:length//4*3]
g_average = 0
e_average = np.average(data[length//4*1:length//4*3]) * 2





fig_data = pl.figure()
data1 = np.array(proj > np.abs(g_average - e_average)/2,dtype = int)
data2 = np.array(proj_m > np.abs(g_average - e_average)/2,dtype = int)
data3 = data1 - data2
xs4 = xs[data3!=0]
data4 = data3[data3!=0]


diff1 = data4[1:-1] - data4[0:-2]
diff2 = data4[1:-1] - data4[2:]


xs5 =np.concatenate([np.array([xs4[0]]), xs4[1:-1][diff1 * diff2 == 0],np.array([xs[-1]])])
data5 = np.concatenate([np.array([data4[0]]), data4[1:-1][diff1 * diff2 == 0],np.array([data4[-1]])])


data6 = np.interp(xs, xs5, data5)
data7 = np.sign(data6)


x_lim = 36
# ys = autocorr(raw_proj,np.arange(n_lags))
pl.subplot(311)
pl.plot(xs,data1 ,'o-', label = 'g, odd')
pl.xlim(0,x_lim)
pl.subplot(312)
pl.plot(xs,data2 ,'o-', label ='g, even')
pl.xlim(0,x_lim)
pl.subplot(313)
pl.plot(xs,data3 ,'o', label = 'diff')
pl.plot(xs4,data4 ,'o-', label = 'filter error')
pl.plot(xs5,data5 ,'o-', label = 'filter single point' )
pl.plot(xs,data7 ,'o-', label = 'fill all spaces' )
pl.xlim(0,x_lim)
pl.legend()





fig = pl.figure()
n_lags = 350
x_lags = xs[0:n_lags]
labels = ['g, odd','g, even','average']
thre_oe = [np.abs(g_average - e_average)/2, np.abs(g_average - e_average)/2,0]
for iraw, raw_proj in enumerate([data7]):
    # raw_proj_d = raw_proj > thre_oe[iraw]
    
    ys = autocorr(raw_proj,np.arange(n_lags))
    pl.plot(x_lags,ys ,'o', label = labels[iraw])
    
    params = lmfit.Parameters()
    params.add('ofs', value=np.min(ys))
    params.add('amplitude', value=np.max(ys))
    params.add('tau', value=x_lags[-1]/2.0, min=0.0)
    result = lmfit.minimize(exp_decay, params, args=(x_lags[1:], ys[1:]))
#        lmfit.report_fit(params)
#        result2 = lmfit.minimize(exp_decay, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)
   
    fig.axes[0].plot(x_lags, -exp_decay(result.params, x_lags, 0), label='Fit, rescaled tau = %.03f ms +/- %.03f ms '%(result.params['tau'].value * 2, result.params['tau'].stderr * 2))
    fig.axes[0].legend(loc=0)
    fig.axes[0].set_ylabel('Intensity [AU]')
    fig.axes[0].set_xlabel('Time [ms]')
    # fig.axes[1].plot(x_lags, exp_decay(result.params, x_lags, ys), marker='s')



data8 = np.array(data7>0)
data9 = np.array(data7<0)
fig = pl.figure()
# n_lags = 50
x_lags = xs[0:n_lags]
labels = ['odd','even']

for iraw, raw_proj in enumerate([data8,data9]):
    # raw_proj_d = raw_proj > thre_oe[iraw]
    
    ys = possibility_of_stay(raw_proj,np.arange(n_lags))
    pl.plot(x_lags,ys ,'o', label = labels[iraw])
    
    params = lmfit.Parameters()
    params.add('ofs', value=np.min(ys))
    params.add('amplitude', value=np.max(ys))
    params.add('tau', value=x_lags[-1]/2.0, min=0.0)
    result = lmfit.minimize(exp_decay, params, args=(x_lags[1:], ys[1:]))
#        lmfit.report_fit(params)
#        result2 = lmfit.minimize(exp_decay, result.params, args=(xs,ys))
    lmfit.report_fit(result.params)
   
    scaling = (1-np.average(ys[-5:])) 
   
    fig.axes[0].plot(x_lags, -exp_decay(result.params, x_lags, 0), label=
                     'Fit, rescaled tau = %.03f ms +/- %.03f ms '%(
                         result.params['tau'].value/scaling, result.params['tau'].stderr/scaling))
    fig.axes[0].legend(loc=0)
    fig.axes[0].set_ylabel('Intensity [AU]')
    fig.axes[0].set_xlabel('Time [ms]')
    # fig.axes[1].plot(x_lags, exp_decay(result.params, x_lags, ys), marker='s')
    

    


xxs=moving_average(xs,n=10)
yys=moving_average(proj-proj_m,n=10)

yys = yys>0
t = xxs*1e-3
x = np.ravel(yys)

# t = xs*1e-3
# x = np.ravel(data7)
plt.figure()
plt.scatter(xs[0:2000], proj[0:2000] - proj_m[0:2000])
plt.plot(t[0:2000]*1e3, x[0:2000],color = 'r' )



omega = np.fft.fft(x)
freq = np.fft.fftfreq(x.size, 1)


freq, pdensity = signal.periodogram(x)   
#plt.psd(x)
#plt.show()
    
xs1=freq*1/(t[1] - t[0])
ys=pdensity

amp0 = (np.max(ys) - np.min(ys))/0.9991
fftys = np.abs(np.fft.fft(ys - np.average(ys)))
fftfs = np.fft.fftfreq(len(ys), xs1[1]-xs1[0])
f0 = np.abs(fftfs[np.argmax(fftys)])

def hybrid_psw(params, x, data):
    
    S2L = params['ofs'] +params['amplitude']*params['kappa']/((x**2*np.pi**2+params['kappa']**2))
    est = S2L
    return data - est

params = lmfit.Parameters()
params.add('ofs',value=np.average(ys),min=-1e-11)
params.add('amplitude', value=1)
params.add('kappa', value=120)
result = lmfit.minimize(hybrid_psw, params, args=(xs1, ys))
lmfit.report_fit(result.params)

F1=result.params['kappa'].value
T1=1/F1*1e3
T=round(T1,3)

print('T=',T)

plt.figure()
plt.legend(loc=0)

# plt.plot(xs1, ys, "-o", linestyle='None',markersize=3)
plt.plot(xs1, ys, "-o",markersize=4)
plt.plot(xs1, -hybrid_psw(result.params, xs1, 0),label=f'T={str(T)}ms')
plt.title('Power Spectral Density')
plt.xlabel('Frequency (Hz)', fontsize=14)
plt.ylabel('Sqp(1/Hz)', fontsize=14)
# plt.ylim([1e-10,1e-1])
plt.xscale('log')
plt.yscale('log')
plt.legend()
plt.show()

fn = os.path.join(r'C:\_Data', 'images/%s_fits.png'%(time.strftime('%Y%m%d/%H%M%S', date)))
fdir = os.path.split(fn)[0]
if not os.path.isdir(fdir):
    os.makedirs(fdir)
kwargs = dict()
plt.savefig(fn, **kwargs)