import numpy as np
import qick as qk

class TimeRabiProgram(qk.AveragerProgram):
    """
    Plays a variable-length qubit drive, optional pre-rotation for X/Y/Z-basis
    measurement, then standard readout.
    Expects in cfg:
      - ro_ch, ro_ch_nqz, ro_length, ro_gain, ro_phase, f_res
      - qubit_ch, qubit_ch_nqz, f_ge
      - pulse_type ∈ {'square','gaussian','drag'}
      - pulse_length (sweep var, in cycles), qubit_gain
      - pi2_gain (for pre-rotations), basis ∈ {'Z','X','Y'}
      - relax_delay (µs)
      - drag params if used: alpha, delta
    """
    def initialize(self):
        cfg = self.cfg

        # Declare generators
        self.declare_gen(ch=cfg["ro_ch"], nqz=cfg["ro_ch_nqz"])
        self.declare_gen(ch=cfg["qubit_ch"], nqz=cfg["qubit_ch_nqz"])

        # Readout path
        self.declare_readout(ch=0, length=cfg["ro_length"],
                             freq=cfg["f_res"], gen_ch=cfg["ro_ch"])

        # Frequencies to regs
        self.f_ro  = self.freq2reg(cfg["f_res"],   gen_ch=cfg["ro_ch"],  ro_ch=0)
        self.f_ge  = self.freq2reg(cfg["f_ge"],    gen_ch=cfg["qubit_ch"])


              # self.add_DRAG(ch=cfg["qubit_ch"][0], name="qubit_pi_ef", sigma=cfg["sigma_ef"][0], length=cfg["sigma_ef"][0]*4,
              #               delta=cfg['delta'][1],alpha=cfg['alpha'][1])
              # self.pi_ef_Pulse_kw = dict(ch=cfg["qubit_ch"][0], freq=self.f_ef_f, style='arb', 
              #                              phase=self.deg2reg(0, gen_ch=cfg["qubit_ch"][0]),
              #                              gain=cfg["pi_ef"][0], 
              #                              waveform="qubit_pi_ef")
              # self.set_pulse_registers(**self.pi_ef_Pulse_kw) 

        # Qubit pulse shape used for the SWEPT pulse (your Rabi drive)
        if cfg['pulse_type'] == 'square':
            self.probe = dict(ch=cfg["qubit_ch"], style="const",
                                     freq=self.f_ge, phase=0,
                                     gain=cfg["qubit_gain"],
                                     length=cfg["pulse_length"]*4)
            self.set_pulse_registers(**self.probe)

        elif cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="rabi", sigma=cfg["pulse_length"],
                           length=cfg["pulse_length"]*4)
            self.probe = dict(ch=cfg["qubit_ch"], style="arb",
                                     freq=self.f_ge, phase=0, gain=cfg["qubit_gain"],
                                     waveform="rabi")
            self.set_pulse_registers(**self.probe)
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="rabi", sigma=cfg["pulse_length"],
                          length=cfg["pulse_length"]*4,
                          alpha=cfg['alpha'], delta=cfg['delta'])
            self.probe = dict(ch=cfg["qubit_ch"], style="arb",
                                     freq=self.f_ge, phase=0, gain=cfg["qubit_gain"],
                                     waveform="rabi")
            self.set_pulse_registers(**self.probe)

        # Readout pulse
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const",
                                 freq=self.f_ro, phase=cfg["ro_phase"],
                                 gain=cfg["ro_gain"], length=cfg["ro_length"])

        # Pre-rotation pulse register for π/2 (used only if basis != 'Z')
        self.gain_pi2 = cfg["pi2_gain"]
        # We'll set phase just-in-time in body()

        if cfg['basis'] == 'Z':
            return  # No rotation for Z-basis
    
        # Apply DRAG pulse for X and Y basis, and then the rotation
        if cfg['basis'] == 'X' or cfg['basis'] == 'Y':
            # Apply DRAG pulse (with alpha and delta) for fixed duration
            self.add_DRAG(ch=self.cfg["qubit_ch"], name="pre_rotation", sigma=self.cfg["sigma"],
                          length=self.cfg["sigma"] * 4,  # Fixed duration for pre-rotation
                          alpha=self.cfg['alpha'], delta=self.cfg['delta'])
    
            # Now apply the pre-rotation with DRAG pulse
            if cfg['basis'] == 'X':
                # R_y(-π/2): Implement by shifting phase +90° on the qubit channel
                # self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="arb",  # Use DRAG waveform
                #                          freq=self.f_ge, phase=self.deg2reg(-90, gen_ch=self.cfg["qubit_ch"]),  # Phase shift for X
                #                          gain=self.gain_pi2,       # Fixed gain for X basis
                #                          waveform="pre_rotation")   # Use the DRAG waveform
                self.pi_2 = dict(ch=self.cfg["qubit_ch"], style="arb",  # Use DRAG waveform
                                         freq=self.f_ge, phase=self.deg2reg(-90, gen_ch=self.cfg["qubit_ch"]),  # Phase shift for X
                                         gain=self.gain_pi2,       # Fixed gain for X basis
                                         waveform="pre_rotation")
                self.set_pulse_registers(**self.pi_2)
            elif cfg['basis'] == 'Y':
                # R_x(+π/2): Phase 0°, Apply DRAG for Y-basis
                self.pi_2 = dict(ch=self.cfg["qubit_ch"], style="arb",  # Use DRAG waveform
                                         freq=self.f_ge, phase=self.deg2reg(0, gen_ch=self.cfg["qubit_ch"]),  # Phase shift for X
                                         gain=self.gain_pi2,       # Fixed gain for X basis
                                         waveform="pre_rotation")
                self.set_pulse_registers(**self.pi_2)
            

        self.sync_all(200)

    def body(self):
        cfg = self.cfg

        # --- The Rabi drive whose length (sigma/const) you sweep
        self.setup_and_pulse(**self.probe)

        # Small buffer to separate drive and pre-rotation
        self.sync_all(self.us2cycles(0.05))
        
        if cfg["basis"] == 'X' or cfg["basis"] == 'Y':
            self.setup_and_pulse(**self.pi_2)

        # Buffer before RO (mixer blanking etc.)
        self.sync_all(self.us2cycles(0.08))

        # --- Readout
        self.measure(pulse_ch=cfg["ro_ch"],
                     adcs=[0],
                     wait=True,
                     adc_trig_offset=self.cfg["adc_trig_offset"],
                     syncdelay=self.us2cycles(cfg["relax_delay"]))
