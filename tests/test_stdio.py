"""Test a real server over stdio using only temporary, generated font data."""

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from mcp import ClientSession, StdioServerParameters, stdio_client

from test_catalogue import write_font

ROOT = Path(__file__).resolve().parents[1]


class StdioTests(unittest.TestCase):
    def test_catalogue_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            fonts = directory / "fonts"
            fonts.mkdir()
            write_font(fonts / "fixture.ttf", "aé서울")
            env = dict(os.environ, FONTSIM_DB=str(directory / "isolated.db"))
            subprocess.run(
                [sys.executable, "ian.py", "index", str(fonts)],
                env=env,
                cwd=ROOT,
                capture_output=True,
                check=True,
                timeout=120,
            )
            asyncio.run(self.check_server(env))

    async def check_server(self, env):
        server = StdioServerParameters(
            command=sys.executable,
            args=["ian.py", "serve"],
            cwd=ROOT,
            env=env,
        )
        async with stdio_client(server) as (r, w), ClientSession(r, w) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            self.assertTrue(
                {"catalogue_fonts", "font_options", "shortlist", "recognize_font"}
                <= names
            )
            catalogue = await session.call_tool("catalogue_fonts", {"lines": ["서울"]})
            self.assertFalse(catalogue.is_error)
            result = json.loads(catalogue.content[0].text)["results"][0]
            self.assertEqual(result["name"], "Fixture")
            self.assertFalse(result["measured"])
            proof = await session.call_tool(
                "font_options",
                {
                    "name": result["source_id"],
                    "lines": ["서울"],
                    "preview": True,
                },
            )
            self.assertFalse(proof.is_error)
            self.assertEqual(json.loads(proof.content[0].text)["default_em"], [0.8])
            self.assertEqual(proof.content[1].mime_type, "image/png")
