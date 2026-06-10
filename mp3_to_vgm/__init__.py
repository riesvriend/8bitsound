"""mp3_to_vgm — convert an MP3 recording into an AY-3-8910 VGM chiptune.

The output `.vgm` / `.vgz` is a timed log of register writes to the MSX
AY-3-8910/YM2149 PSG, playable by https://hrubix.github.io/VGM_Analyzer/.
"""

__version__ = "0.1.0"

# MSX standard AY-3-8910 input clock (3.579545 MHz / 2).
MSX_AY_CLOCK = 1789772
DEFAULT_FPS = 50
