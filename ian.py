"""Index local font folders or serve Ian's tools over MCP stdio."""

import argparse
import json
import multiprocessing
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="Index trusted local font folders")
    index.add_argument("folders", nargs="+", type=Path)
    commands.add_parser("serve", help="Run the MCP server over stdio")
    commands.add_parser("status", help="Show local index counts")
    args = parser.parse_args()
    if args.command == "serve":
        from mcp_server import server

        server.run()
        return

    import fontsim
    import font_catalogue

    if args.command == "index":
        folders = list(dict.fromkeys(p.expanduser().resolve() for p in args.folders))
        for p in folders:
            if not p.is_dir():
                parser.error(f"Missing font directory: {p}")
        fontsim.cmd_index(argparse.Namespace(dirs=folders))
        roots = font_catalogue.saved_roots(fontsim.DB_PATH)
        # An additional index run must preserve earlier source-only files too.
        folders = list(dict.fromkeys([*roots, *map(str, folders)]))
        print(json.dumps(font_catalogue.build(fontsim.DB_PATH, folders), indent=2))
        return

    from catalogue_store import catalogue_fonts

    try:
        print(json.dumps(catalogue_fonts(), indent=2))
    except LookupError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
