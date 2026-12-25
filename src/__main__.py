"""Entry point: ``uv run python -m src <command> [options]``."""

import sys

import fire

from src.cli import CLI


def main() -> None:
    """Expose the :class:`CLI` commands through Python Fire."""
    fire.Fire(CLI)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("Process interrupted by user.", file=sys.stderr)
        sys.exit(1)
