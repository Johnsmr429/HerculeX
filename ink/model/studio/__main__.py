import sys

import ink.model.studio as studio

{"fetch": studio.fetch, "status": studio.status}.get(
    sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(studio.__doc__)
)()
