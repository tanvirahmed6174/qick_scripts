import json
import os

# Configuration class that handles different setups
class DeviceConfig:
    def __init__(self, hw_cfg=None, readout_cfg=None, qubit_cfg=None):
        # Set default configurations or provided ones
        self.hw_cfg = hw_cfg or self.default_hw_cfg()
        self.readout_cfg = readout_cfg or self.default_readout_cfg()
        self.qubit_cfg = qubit_cfg or self.default_qubit_cfg()
        print(hw_cfg)

    def default_hw_cfg(self):
        """ Default hardware configuration (generic) """
        return {
            "ro_ch": 0,
            "ro_ch_nqz": 1,
            "qubit_ch": 3,
            "qubit_ch_nqz": 1,
            "output_ch": [0],
            'qubit2_ch': 2,
            'qubit2_ch_nqz': 1,
        }

    def default_readout_cfg(self):
        """ Default readout configuration """
        return {
            "ro_length": 2000,  # [Clock ticks]
            'ro_adc_length': 1500,  # [Clock ticks]
            "f_res": 44.5,  # [MHz]
            "ro_phase": 4077539355,
            "adc_trig_offset": 175,  # [Clock ticks]
            "ro_gain": 4000,  # 1 - 32000
            "threshold": -1.85,
            "ar_delay": 3
        }

    def default_qubit_cfg(self):
        """ Default qubit configuration """
        return {
            'pulse_type': 'drag',
            'sigma': 20,
            'pi_gain': 8950,
            'pi2_gain': 4475,
            'f_ge': 1105.6,
            'sigma_ef': 20,
            'f_ef': 1062.5,
            'relax_delay': 400,
            'pi_ef': 6933,
            'reset_threshold': 4000,
            'delta': 45,
            'alpha': 0.0262,
        }

    def save_to_file(self, filename="device_config.json"):
        """ Save current configuration to a JSON file """
        config_dict = {
            "hw_cfg": self.hw_cfg,
            "readout_cfg": self.readout_cfg,
            "qubit_cfg": self.qubit_cfg
        }
        with open(filename, 'w') as f:
            json.dump(config_dict, f, indent=4)

    @staticmethod
    def load_from_file(filename="device_config.json"):
        """ Load configuration from a JSON file """
        if os.path.exists(filename):
            with open(filename, 'r') as f:
                config_dict = json.load(f)
                return DeviceConfig(config_dict['hw_cfg'], config_dict['readout_cfg'], config_dict['qubit_cfg'])
        else:
            print(f"File {filename} not found. Using default configuration.")
            return DeviceConfig()
