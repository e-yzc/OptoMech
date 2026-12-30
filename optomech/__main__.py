"""Use the same entry point for module invocation and the installed CLI."""

from . import main

if __name__ == "__main__":
    raise SystemExit(main())
