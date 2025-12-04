import sys
import os
import Pyro4
from qick import QickConfig
import qick as qk
from pprint import pprint
from scipy import signal
import numpy as np
import time
from datetime import datetime
import matplotlib.pyplot as plt
from tqdm import tqdm
import lmfit

def run_qick_setup(script_path, ns_host="192.168.20.101", ns_port=8888, proxy_name="myqick"):
    """
    Setup and configure the Qick system with adjustable paths for imports.
    
    Parameters:
    - script_path (str): Directory path for importing QICK modules and scripts.
    - ns_host (str): The host IP address for the Pyro4 nameserver.
    - ns_port (int): The port number for the Pyro4 nameserver.
    - proxy_name (str): The name of the proxy for the Qick system.
    """
    # Add the path to the single_qubit directory to sys.path
    single_qubit_path = r'C:\qick_scripts'
    if single_qubit_path not in sys.path:
        sys.path.append(single_qubit_path)

    # Now import single_qubit after adding its path
    from single_qubit import QICK_pulse_grapher
    from single_qubit import PulseSequences

    # Change working directory to the specified script path
    os.chdir(script_path)

    # Pyro4 configuration
    Pyro4.config.SERIALIZER = "pickle"
    Pyro4.config.PICKLE_PROTOCOL_VERSION = 4

    # Locate the Pyro4 nameserver
    ns = Pyro4.locateNS(host=ns_host, port=ns_port)

    # Print the nameserver entries: you should see the QickSoc proxy
    for k, v in ns.list().items():
        print(k, v)

    # Connect to the Qick system proxy
    soc = Pyro4.Proxy(ns.lookup(proxy_name))

    # Fetch and print the configuration for the Qick system
    soccfg = QickConfig(soc.get_cfg())
    print(soccfg)

    return soccfg
