#Written By Tal Summer 2021.

import time
import pyvisa
# import objectsharer
if 1:
    import os
    try:
        from IPython import get_ipython
        get_ipython().magic('clear')
    except:
        pass

    os.system(r'C:\qrlab_3\clear.bat')
    os.system(r'C:\qrlab_3\start.bat')
    time.sleep(3)
# import time


# import visa
# if 1:
#     import os
#     os.system(r'C:\qrlab_3\start.bat')
#     time.sleep(1)

# from .mclient import instruments    
from mclient import instruments


if 0:  ### Lab Brick 
     twpa_pump = instruments.create('twpa_pump', 'LabBrick_RFSource', serial=21515, use_extref=False) # Resonater 2

if 0:  ### Wind Freak % channel_index 0 ->Resoanter  and  channel_index 1 -> qubit drive_5500
    WindFreak = instruments.create('WindFreak', 'WFT1153', channel_index = 0, serial='1244', COM_adrs='COM7')
  
if 0:  ### Wind Freak channel_dex=0 qubit drive  1-> ro 
    WindFreak_CHARGE = instruments.create('WindFreak_CHAGRE', 'WFT1153', channel_index =0, serial='1266', COM_adrs='COM3')    
  
if 0:
    q_gen = instruments.create('q_gen', 'Agilent_Generator', address='USB0::0x0957::0x1F01::MY49060567::INSTR')

if 1:  ### Yoko
    yoko = instruments.create('yoko','Yokogawa_7651_new',address='GPIB0::4::INSTR')
    
if 0:
    # yoko = instruments.create('yoko','Yokogawa_gs200_downgraded',address='GPIB0::1::INSTR')
    # yoko = instruments.create('yoko','Yokogawa_GS200',address='GPIB0::1::INSTR')
    # yoko = instruments.create('yoko','Yokogawa_210_test',address='GPIB0::1::INSTR')
    yoko = instruments.create('yoko','Yokogawa_7651_new',address='GPIB0::1::INSTR')
    
if 0:  ### Yoko
    Tr_yoko = instruments.create('Tr_yoko','Yokogawa_7651_new',address='GPIB1::6::INSTR')
    
if 0: ### Radiator Yoko
    Radiator_Yoko = instruments.create('Radiator_Yoko','Yokogawa_7651_new',address='GPIB0::4::INSTR')

if 0:#singal_core
    SC_pumping = instruments.create('SC_pumping', 'SC5511A', devid= '10001C09')

if 0:  ### Readout
    readout = instruments.create('readout', 'Readout_Info', IQe=(1.0), IQg=(0.1),
                                IQe_radius= 1 , rfsource1='LabBrick', rfsource2='WindFreak',
                                pulse_len=300, readout_chan='2m1', acq_chan='1m1')

if 0:  ### Qubit1ge
    qubit1ge = instruments.create('qubit1ge', 'Qubit_Info',
                              deltaf=-100e6,
                              pi_amp=0.137,
                              pi2_amp=0,
                              drag=0,
                              pi_amp_quasilective=.01,
                              pi_amp_selective=.8,
                              rotation='Gaussian',
                              w=20,
                              w_quasilective=160, #120,
                              w_selective=100,
                              channels='1,2',
                              sideband_channels='I1,Q1',
                              sideband_phase=-0.15)

os.system(r'C:\qrlab_3\start_QRLab.bat') 