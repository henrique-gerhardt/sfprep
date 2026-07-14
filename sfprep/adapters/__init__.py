"""Importing this package registers all adapters with the registry.

To add a dataset: create sfprep/adapters/<name>.py (copy _template.py) and add
its import below.
"""

from . import flow360  # noqa: F401
from . import replica360  # noqa: F401
from . import mpf  # noqa: F401
from . import chairs360  # noqa: F401
from . import flowscape  # noqa: F401

# Add your new adapter import here, e.g.:
# from . import flowscape  # noqa: F401
