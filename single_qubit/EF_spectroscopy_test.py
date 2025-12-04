import unittest
from qsdm.calibration import EFSpectroscopy
from qsdm.calibration.qubit_spectroscopy_ef import EFPulseProbe
from qick import QickConfig
import Pyro4
from qsdm.utils import PulseSequences

# -------------------------------------------------
# Build local connection
Pyro4.config.SERIALIZER = "pickle"
Pyro4.config.PICKLE_PROTOCOL_VERSION = 4

ns_host = "192.168.0.102"
ns_port = 8888
proxy_name = "myqick"

ns = Pyro4.locateNS(host=ns_host, port=ns_port)

soc = Pyro4.Proxy(ns.lookup(proxy_name))
soccfg = QickConfig(soc.get_cfg())
# -------------------------------------------------

# Configuration dictionary
config_dict = {
    "qubit":
        {
            "ch": 2,  # DAC channel index
            "phase": 45,  #
            "nqz": 2,  # nyquist zone
            "freq": 0,  # probe frequency [MHz] ?usage
            "gain": 10000,  # probe gain [DAC units]
            "length": 0,  # probe length [us] ?usage
            "g_avg": 0,  # g state average
            "e_avg": 0,  # e state average
            "f_avg": 0,  # f state average
            "ge": {
                "freq": 5599.60,  # [MHz]
                "pi_gain": 4238,  # [DAC units]
                "half_pi_gain": 4238 // 2,  # [DAC units]
                "sigma": 0.05,  # [us]
                "selective_pi_gain": 1021,  # [DAC units]
                "selective_sigma": 0.2,  # [us]
                "threshold": None  # int
            },
            "ef": {
                "freq": 5402.28,  # [MHz]
                "pi_gain": 5000,  # [DAC units]
                "sigma": 0.05,  # [us]
                "selective_pi_gain": 0,  # [DAC units]
                "selective_sigma": 0,  # [us]
                "threshold": None  # int
            }
        },
    "res":
        {
            "ch": 0,  # DAC channel index
            "phase": 0,  #
            "nqz": 2,  # nyquist zone
            "freq": 6585.26,  # [MHz]
            "gain": 500,  # [DAC units]
            "length": 5,  # [us]
            "sigma": 0  # [us]
        },
    "storage":
        {
            "ch": 0,  # DAC channel index
            "phase": 0,  #
            "nqz": 0,  # nyquist zone
            "freq": 0,  # [MHz]
            "gain": 0,  # [DAC units]
            "length": 0,  # [us]
            "sigma": 0  # [us]
        },
    "readout":
        {
            "ch": 0,  # ADC channel index
            "phase": 0,  #
            "adc_trig_offset": 160,  # [clock ticks]
            "length": 5,  # Window length [us]
            "relax_delay": 100  # [us]
        },
    "expt":  # Experiment related parameters
        {
            "reps": 1,  # inner repeat times
            "rounds": 1,  # outer loop times
            "soft_avgs": 1,  # soft average (only for decimated readout)
            "start": 5390,  # parameters sweep
            "step": 20 / 100,  # parameters sweep
            "expts": 1,  # parameters sweep
            "post_ge": True
        }
}

class TestEFSpec(unittest.TestCase):
    def setUp(self) -> None:
        self.efSpec = EFSpectroscopy(soc=soc, soccfg=soccfg, config=config_dict)
        self.datalist = None

    def test_create(self):
        obj_temp = self.efSpec.create()
        # print(obj_temp)
        pulse_obj = PulseSequences(obj_temp)
        pulse_obj.plotPulsesGain("EF Spectroscopy pulse sequences")
        self.assertIsInstance(obj_temp, EFPulseProbe)

    def test_run(self):
        self.datalist = self.efSpec.run()
        self.assertIsNotNone(self.datalist)


if __name__ == '__main__':
    unittest.main()

