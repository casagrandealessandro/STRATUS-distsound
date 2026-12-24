"""dB-aware numeric attributes.

Any numeric value assigned as an attribute of a class using ``DBAttrs`` (or of
a ``DBNamespace``) is transparently wrapped in a thin subclass of its original
type (int, float, complex or numpy.ndarray) that adds a ``.dB()`` method:

    formation.performance.range_gain.dB()        # 10*log10(x)
    layer.reflectivity.dB()
    inst.performance.some_amplitude.dB(amplitude=True)   # 20*log10(|x|)

The wrapped values behave exactly like the originals (same arithmetic,
isinstance checks, numpy interoperability); only the extra method is added.
"""

from types import SimpleNamespace

import numpy as np


def _to_db(value, amplitude):
    """Return the value in dB as a plain float or numpy array."""
    magnitude = np.abs(np.asarray(value))
    result = (20.0 if amplitude else 10.0) * np.log10(magnitude)
    return float(result) if result.ndim == 0 else result


class _DBMethod:
    __slots__ = ()

    def dB(self, amplitude=False):
        """Convert to decibels.

        amplitude=False -> power quantity:     10*log10(|x|)
        amplitude=True  -> amplitude quantity: 20*log10(|x|)
        """
        return _to_db(self, amplitude)


class DBInt(_DBMethod, int):
    __slots__ = ()


class DBFloat(_DBMethod, float):
    __slots__ = ()


class DBComplex(_DBMethod, complex):
    __slots__ = ()


class DBArray(np.ndarray):
    """numpy array view that adds a .dB() method."""

    def dB(self, amplitude=False):
        """Convert to decibels (see _DBMethod.dB)."""
        return _to_db(self.view(np.ndarray), amplitude)

    def __repr__(self):
        return repr(self.view(np.ndarray))


def as_db(value):
    """Wrap numeric values so they expose .dB(); return anything else unchanged."""
    if isinstance(value, (bool, np.bool_, _DBMethod, DBArray)):
        return value
    if isinstance(value, np.ndarray):
        return value.view(DBArray) if np.issubdtype(value.dtype, np.number) else value
    if isinstance(value, (int, np.integer)):
        return DBInt(value)
    if isinstance(value, (float, np.floating)):
        return DBFloat(value)
    if isinstance(value, (complex, np.complexfloating)):
        return DBComplex(value)
    return value


class DBAttrs:
    """Mixin: numeric attributes assigned on the instance gain a .dB() method."""

    def __setattr__(self, name, value):
        super().__setattr__(name, as_db(value))


class DBNamespace(DBAttrs, SimpleNamespace):
    """SimpleNamespace whose numeric attributes gain a .dB() method."""

    def __init__(self, **kwargs):
        super().__init__()
        for key, value in kwargs.items():
            setattr(self, key, value)
