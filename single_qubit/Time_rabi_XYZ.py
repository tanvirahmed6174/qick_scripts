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

        # Qubit pulse shape used for the SWEPT pulse (your Rabi drive)
        if cfg['pulse_type'] == 'square':
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="const",
                                     freq=self.f_ge, phase=0,
                                     gain=cfg["qubit_gain"],
                                     length=cfg["pulse_length"]*4)
        elif cfg['pulse_type'] == 'gaussian':
            self.add_gauss(ch=cfg["qubit_ch"], name="rabi", sigma=cfg["pulse_length"],
                           length=cfg["pulse_length"]*4)
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb",
                                     freq=self.f_ge, phase=0, gain=cfg["qubit_gain"],
                                     waveform="rabi")
        elif cfg['pulse_type'] == 'drag':
            self.add_DRAG(ch=cfg["qubit_ch"], name="rabi", sigma=cfg["pulse_length"],
                          length=cfg["pulse_length"]*4,
                          alpha=cfg['alpha'], delta=cfg['delta'])
            self.set_pulse_registers(ch=cfg["qubit_ch"], style="arb",
                                     freq=self.f_ge, phase=0, gain=cfg["qubit_gain"],
                                     waveform="rabi")

        # Readout pulse
        self.set_pulse_registers(ch=cfg["ro_ch"], style="const",
                                 freq=self.f_ro, phase=cfg["ro_phase"],
                                 gain=cfg["ro_gain"], length=cfg["ro_length"])

        # Pre-rotation pulse register for π/2 (used only if basis != 'Z')
        self.gain_pi2 = cfg["pi2_gain"]
        # self.rot_len  = cfg.get("rot_length", cfg["pulse_length"])  # Short π/2 is fine
        # We'll set phase just-in-time in body()

        self.synci(200)

    def play_pre_rotation(self, basis):
        """
        basis: 'Z' | 'X' | 'Y'
        X-basis => DRAG + R_y(-pi/2)
        Y-basis => DRAG + R_x(+pi/2)
        """
        if basis == 'Z':
            return  # No rotation for Z-basis
    
        # Apply DRAG pulse for X and Y basis, and then the rotation
        if basis == 'X' or basis == 'Y':
            # Apply DRAG pulse (with alpha and delta) for fixed duration
            self.add_DRAG(ch=self.cfg["qubit_ch"], name="pre_rotation", sigma=self.cfg["sigma"],
                          length=self.cfg["sigma"] * 4,  # Fixed duration for pre-rotation
                          alpha=self.cfg['alpha'], delta=self.cfg['delta'])
    
            # Now apply the pre-rotation with DRAG pulse
            if basis == 'X':
                # R_y(-π/2): Implement by shifting phase +90° on the qubit channel
                self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="arb",  # Use DRAG waveform
                                         freq=self.f_ge, phase=self.deg2reg(-90, gen_ch=self.cfg["qubit_ch"]),  # Phase shift for X
                                         gain=self.gain_pi2,       # Fixed gain for X basis
                                         waveform="pre_rotation")   # Use the DRAG waveform
            elif basis == 'Y':
                # R_x(+π/2): Phase 0°, Apply DRAG for Y-basis
                self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="arb",  # Use DRAG waveform
                                         freq=self.f_ge, phase=0,
                                         gain=self.gain_pi2,        # Fixed gain for Y basis
                                         waveform="pre_rotation")   # Use the DRAG waveform
            
            # Pulse with the applied parameters (DRAG pulse + rotation)
            self.pulse(ch=self.cfg["qubit_ch"])

    def body(self):
        cfg = self.cfg

        # --- The Rabi drive whose length (sigma/const) you sweep
        # self.pulse(ch=cfg["qubit_ch"])
        
        self.setup_and_pulse(ch=cfg["qubit_ch"], style="const",
                                 freq=self.f_ge, phase=0,
                                 gain=cfg["qubit_gain"],
                                 length=cfg["pulse_length"]*4)

        # Small buffer to separate drive and pre-rotation
        self.sync_all(self.us2cycles(0.05))

        # --- Pre-rotation to select measurement basis
        # self.play_pre_rotation(cfg["basis"])
        
        
        self.add_DRAG(ch=self.cfg["qubit_ch"], name="pre_rotation", sigma=self.cfg["sigma"],
                      length=self.cfg["sigma"] * 4,  # Fixed duration for pre-rotation
                      alpha=self.cfg['alpha'], delta=self.cfg['delta'])
        
        if cfg["basis"] == 'X':
            self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="arb",  # Use DRAG waveform
                                     freq=self.f_ge, phase=self.deg2reg(-90, gen_ch=self.cfg["qubit_ch"]),  # Phase shift for X
                                     gain=self.gain_pi2,       # Fixed gain for X basis
                                     waveform="pre_rotation")
            self.pulse(ch=self.cfg["qubit_ch"])
            
            # self.setup_and_pulse(ch=self.cfg["qubit_ch"], style="arb",  # Use DRAG waveform
            #                          freq=self.f_ge, phase=self.deg2reg(-90, gen_ch=self.cfg["qubit_ch"]),  # Phase shift for X
            #                          gain=self.gain_pi2,       # Fixed gain for X basis
            #                          waveform="pre_rotation")
            
        if cfg["basis"] == 'Y':
            
            self.set_pulse_registers(ch=self.cfg["qubit_ch"], style="arb",  # Use DRAG waveform
                                     freq=self.f_ge, phase=0,
                                     gain=self.gain_pi2,        # Fixed gain for Y basis
                                     waveform="pre_rotation")
            self.pulse(ch=self.cfg["qubit_ch"])
            
            
            # self.setup_and_pulse(ch=self.cfg["qubit_ch"], style="arb",  # Use DRAG waveform
            #                          freq=self.f_ge, phase=self.deg2reg(0, gen_ch=self.cfg["qubit_ch"]),  # Phase shift for X
            #                          gain=self.gain_pi2,       # Fixed gain for X basis
            #                          waveform="pre_rotation")
            

        # Buffer before RO (mixer blanking etc.)
        self.sync_all(self.us2cycles(0.08))

        # --- Readout
        self.measure(pulse_ch=cfg["ro_ch"], adcs=[0], wait=True,
                     syncdelay=self.us2cycles(cfg["relax_delay"]))
