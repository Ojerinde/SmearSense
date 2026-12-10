"""Per-source converters to the common format in ``smearsense.schema``.

A converter is added only after its source's files have been opened and read; the
facts each one relies on are stated in its module docstring. All boxes are in the
displayed image frame (see ``smearsense.imageio``).
"""
from . import bowen, colombia, ghana, nlm, nmaist, shaka

CONVERTERS = {
    shaka.KEY: shaka.convert,
    colombia.KEY: colombia.convert,
    ghana.KEY: ghana.convert,
    nlm.KEY: nlm.convert,
    nmaist.KEY: nmaist.convert,
    bowen.KEY: bowen.convert,
}
