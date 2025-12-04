import matplotlib.pyplot as plt
from numpy import abs
from qick import RAveragerProgram
from qick import QickConfig
from typing import Dict, Any
from qsdm.utils import Operations, ConfigObj
from copy import deepcopy

import numpy as np
import scipy.optimize as sciopt


class EFPulseProbe(RAveragerProgram):
    """
    QICK class for qubit ef spectroscopy
    """
    def __init__(self, soccfg: QickConfig | Any, config: Dict):
        """

        :param soccfg: SOC configuration
        :param config: Configuration dictionary
        """
        self.soccfg = soccfg
        self.config = ConfigObj(config=config)
        super().__init__(soccfg=soccfg, cfg=config["expt"])

    def initialize(self):
        config = self.config

        # Declare readout DAC channel
        self.declare_gen(ch=config.res.ch, nqz=config.res.nqz)
        # Declare qubit channel
        self.declare_gen(ch=config.qubit.ch, nqz=config.qubit.nqz)

        # Configure the readout lengths and downconversion frequencies
        self.declare_readout(ch=config.readout.ch,
                             length=self.soccfg.us2cycles(us=config.readout.length),
                             freq=config.res.freq, gen_ch=config.res.ch)

        # Get register page address for qubit channel
        self.q_reg_page = self.ch_page(self.config.qubit.ch)
        # Get frequency register address for qubit channel
        self.q_freq_reg = self.sreg(gen_ch=config.qubit.ch, name="freq")
        # Set ef frequency register
        self.q_ef_freq_reg = 4

        # Convert readout frequency to from MHz to register value (clock ticks)
        self.res_freq = self.soccfg.freq2reg(f=config.res.freq, gen_ch=config.res.ch, ro_ch=config.readout.ch)
        # Convert qubit ge frequency from MHz to register value (clock ticks)
        self.ge_freq = self.soccfg.freq2reg(f=config.qubit.ge.freq, gen_ch=config.qubit.ch)

        # Convert start/step frequencies
        self.start_freq = self.soccfg.freq2reg(f=config.expt.start, gen_ch=config.qubit.ch)
        self.step_freq = self.soccfg.freq2reg(f=config.expt.step, gen_ch=config.qubit.ch)

        # Save start frequency to ef register
        self.safe_regwi(self.q_reg_page, self.q_ef_freq_reg, self.start_freq, comment = 'freq = ' + str(self.start_freq))

        # Add pulses to qubit and readout channels respectively
        # Readout channel
        self.set_pulse_registers(ch=config.res.ch, style="const", freq=self.res_freq,
                                 phase=config.res.phase, gain=config.res.gain,
                                 length=self.soccfg.us2cycles(us=config.res.length, gen_ch=config.res.ch))

        # Qubit channel
        # Set Pi pulse waveform
        self.add_gauss(ch=self.config.qubit.ch, name="qubit_ge_pi",
                       sigma=self.soccfg.us2cycles(us=config.qubit.ge.sigma, gen_ch=config.qubit.ch),
                       length=(self.soccfg.us2cycles(us=config.qubit.ge.sigma, gen_ch=config.qubit.ch) * 4))

        self.add_gauss(ch=self.config.qubit.ch, name="qubit_ef_pi",
                       sigma=self.soccfg.us2cycles(us=self.config.qubit.ef.sigma, gen_ch=self.config.qubit.ch),
                       length=(self.soccfg.us2cycles(us=self.config.qubit.ef.sigma, gen_ch=self.config.qubit.ch) * 4))

        # Give tProc time to generate pulses (400 ticks)
        self.sync_all(t=200)

    def body(self):
        # Qubit channel
        self.set_pulse_registers(ch=self.config.qubit.ch, style="arb", freq=self.ge_freq,
                                 phase=self.soccfg.deg2reg(deg=self.config.qubit.phase,
                                                           gen_ch=self.config.qubit.ch),
                                 gain=self.config.qubit.ge.pi_gain, waveform="qubit_ge_pi")
        # Fire ge Pi pulse
        self.pulse(ch=self.config.qubit.ch)

        # Align channels and wait 50 ns
        self.sync_all(self.soccfg.us2cycles(us=0.05))

        # Set ef probe pulse
        self.set_pulse_registers(ch=self.config.qubit.ch, style="arb", freq=self.start_freq,
                                 phase=self.soccfg.deg2reg(deg=self.config.qubit.phase, gen_ch=self.config.qubit.ch),
                                 gain=self.config.qubit.ef.pi_gain, waveform="qubit_ef_pi")

        # Update qubit channel frequency register
        self.mathi(self.q_reg_page, self.q_freq_reg, self.q_ef_freq_reg, "+", 0)

        # Fire ef pulse
        self.pulse(ch=self.config.qubit.ch)

        # Align channels and wait 50 ns
        self.sync_all(self.soccfg.us2cycles(us=0.05))

        if self.config.expt.post_ge:
            # Fire second ge Pi pulse
            # Qubit channel
            self.set_pulse_registers(ch=self.config.qubit.ch, style="arb",
                                     freq=self.ge_freq,
                                     phase=self.soccfg.deg2reg(
                                         deg=self.config.qubit.phase,
                                         gen_ch=self.config.qubit.ch),
                                     gain=self.config.qubit.ge.pi_gain,
                                     waveform="qubit_ge_pi")
            # Fire pulse
            self.pulse(ch=self.config.qubit.ch)
            # Align channels and wait 50 ns
            self.sync_all(self.soccfg.us2cycles(us=0.05))

        # Trigger measurement, play measurement pulse, and wait enough time for qubit to relax
        self.measure(pulse_ch=self.config.res.ch, adcs=[self.config.readout.ch],
                     adc_trig_offset=self.config.readout.adc_trig_offset,
                     wait=True, syncdelay=self.soccfg.us2cycles(us=self.config.readout.relax_delay,
                                                                ro_ch=self.config.readout.ch))

    def update(self):
        # Update frequency list index
        self.mathi(self.q_reg_page, self.q_ef_freq_reg, self.q_ef_freq_reg, "+", self.step_freq)


class EFSpectroscopy(Operations):
    """
    Measure qubit ef frequency
    """
    def __init__(self, soc, soccfg, config):
        """

        :param soc: SOC object (from pyro4)
        :param soccfg: SOC configuration object (from pyro4)
        :param config: Configuration dictionary
        """
        super().__init__(soccfg=soccfg, config=config)
        self.soc = soc
        self.soccfg = soccfg
        self.config = config
        self.qick_obj = None

    def create(self, config=None) -> EFPulseProbe:
        """
        Create QICK object

        :param config: Updated configuration dictionary

        :return: QICK object
        """
        if config is not None:
            self.config = config
            obj_temp = EFPulseProbe(soccfg=self.soccfg, config=config)
        else:
            obj_temp = EFPulseProbe(soccfg=self.soccfg, config=self.config)

        self.qick_obj = obj_temp

        return obj_temp

    def run(self,
            post_ge: bool = True, load_pulses: bool = True, progress: bool = True,
            **kwargs) -> [list, list, list]:
        """
        Run experiment and auto save configuration, figure and raw data

        :param post_ge: Shoot ge pi pulse after ef probe pulse if True, default: True
        :param load_pulses: Fire pulse sequence if true, default: true
        :param progress: Show progress bar if true, default: true
        :param kwargs:

        :return: Raw data list
        """
        # Save configuration
        self.save_configuration(config=self.config, name="qubit_ef_spec")

        config = deepcopy(self.config)
        config["expt"]["post_ge"] = post_ge
        obj_temp = self.create(config=config)

        expt_pts, avgi, avgq = obj_temp.acquire(soc=self.soc,
                                                load_pulses=load_pulses,
                                                progress=progress,
                                                **kwargs)

        amp_list = abs(avgi[0][0] + 1j * avgq[0][0])

        di = obj_temp.di_buf[0].reshape((self.config["expt"]["expts"], self.config["expt"]["reps"])) / obj_temp.soccfg.us2cycles(obj_temp.config.readout.length)
        dq = obj_temp.dq_buf[0].reshape((self.config["expt"]["expts"], self.config["expt"]["reps"])) / obj_temp.soccfg.us2cycles(obj_temp.config.readout.length)

        data_dict = {"freq": expt_pts, "avgi": avgi[0][0], "avgq": avgq[0][0],
                     "di": di, "dq": dq}

        # Save data
        self.save_data(data=data_dict, name="qubit_spec_ef", file_name=self.config["expt"]["hdf5"])

        # Plot and save figure
        self.plot(expt_pts=expt_pts, avgi=avgi, avgq=avgq)

        return expt_pts, avgi, avgq

    def plot(self, expt_pts, avgq, avgi):
        """

        :return:
        """

        fig, axes = plt.subplots(2, 1, )  # figsize=(13,13))
        plt.suptitle('qubit ef spectroscopy')

        amp = abs(avgi[0][0] + 1j * avgq[0][0])
        phase = np.angle(np.exp(1j * np.pi / 2) * (avgi[0][0] + 1j * avgq[0][0]), deg=True)

        axes[0].plot(expt_pts, amp, 'o-', label='amp')
        axes[1].plot(expt_pts, phase, 'o-', label='phase')

        fmax = expt_pts[np.argmax(np.abs(avgi[0][0] + 1j * avgq[0][0]))]

        def func(x, *p):
            x0, sigma, bg, amp = p
            return bg + amp * np.exp(-(x - x0) ** 2 / (2 * sigma ** 2))

        if amp.mean() < 0.5 * (amp.max() + amp.min()):
            x0 = [expt_pts[amp.argmax()], 0.1 * 10, amp.mean(), amp.max() - amp.min()]
        else:
            x0 = [expt_pts[amp.argmin()], 0.1 * 10, amp.mean(), -amp.max() + amp.min()]

        pres, pcov = sciopt.curve_fit(func, expt_pts, amp, x0)
        axes[0].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        print(pres)
        axes[0].legend()

        if amp.mean() < 0.5 * (amp.max() + amp.min()):
            x0 = [expt_pts[phase.argmax()], 0.1 * 10, phase.mean(), phase.max() - phase.min()]
        else:
            x0 = [expt_pts[phase.argmin()], 0.1 * 10, phase.mean(), -phase.max() + phase.min()]

        pres, pcov = sciopt.curve_fit(func, expt_pts, phase, x0)
        axes[1].plot(expt_pts, func(expt_pts, *pres), label='f={:.10g} MHz'.format(pres[0]))
        # axes[1].set_xlim(3080,3105)
        print(pres)
        axes[1].legend()

        self.save_figure(name="qubit_ef_spec")

        plt.show()
