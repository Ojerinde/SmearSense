"""Per-source converters to the common format in ``smearsense.schema``."""
from . import bowen, colombia, ghana, nlm, nmaist, shaka

CONVERTERS = {
    shaka.KEY: shaka.convert,
    colombia.KEY: colombia.convert,
    ghana.KEY: ghana.convert,
    nlm.KEY: nlm.convert,
    nmaist.KEY: nmaist.convert,
    bowen.KEY: bowen.convert,
}
