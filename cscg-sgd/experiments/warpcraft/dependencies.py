"""Optional runtime components for fresh WarpCraft navigation runs."""
from importlib import import_module
import os


def require_warpcraft():
    try:
        import_module("warpcraft")
        import_module("warpcraft.env.new_memory_maze")
    except (ImportError, OSError):
        raise SystemExit(
            "Run uv sync --locked --extra warpcraft at the repository root to generate new 3D data. "
            "To draw the bundled results, run python study/paper/make_3d.py from the archive root."
        ) from None


def visual_adapter():
    """Use the paper adapter unless an external adapter is requested."""
    name = os.environ.get("WARPCRAFT_VISUAL_ADAPTER")
    if name:
        try:
            module = import_module(name)
        except (ImportError, OSError) as error:
            raise SystemExit(f"Could not load WARPCRAFT_VISUAL_ADAPTER: {error}") from None
        if all(callable(getattr(module, f, None)) for f in ("perceive", "build_planner")):
            return module
        raise SystemExit(f"{name} must provide perceive and build_planner")
    from . import adapter
    return adapter
