"""Shared interface constants for the row tile. No training or HDL dependencies."""
from pathlib import Path

VARIANTS = ('dense8', 'dense4', 'thales_wide', 'thales9', 'thales17', 'even17')
CORES = VARIANTS + ('dense4_pack',)
VECTORS = Path('private/rtlvec')
LANES = 16
FRACTION = {'thales_wide': 14, 'thales9': 0, 'thales17': 8, 'even17': 8}
LENGTH = {'dense4': 8, 'dense4_pack': 8}  # Maximum inner length in pairs, otherwise 64.


def accumulation_width(name):
    if name in FRACTION:
        return 22 + FRACTION[name]
    return 16 if name in LENGTH else 23


def weight_width(name):
    if name in FRACTION:
        return LANES * 9 + 2
    return LANES * (8 if name in LENGTH else 16)

# The four implementations also evaluated with a resident weight and scale store.
BANKS = ('dense8', 'dense4_pack', 'thales17', 'even17')


def gain_fraction(name):
    return 18 if name == 'dense4_pack' else 22


def bank_width(name):
    # Signed results after applying the unsigned 16-bit scale, before activation rescale.
    return 34 if name == 'dense4_pack' else accumulation_width(name)+16
