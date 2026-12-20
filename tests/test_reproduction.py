"""Check every documented GPU dry-run against its archived request, offline."""

import json
from pathlib import Path
import shlex
import unittest

from scripts.archive import load
from scripts.cloud import cli, request_for


class DocumentedPlans(unittest.TestCase):
    def test_from_scratch_commands(self):
        root = Path(__file__).resolve().parents[1]
        archives = root / "results/raw"
        seen = set()
        for line in (root / "docs/reproduce.md").read_text().splitlines():
            if not line.startswith("python -m scripts.cloud "):
                continue
            args = cli(shlex.split(line)[3:])
            self.assertFalse(args.execute, "docs must be safe to paste as a dry run")
            with self.subTest(run=args.id):
                plan = json.loads(json.dumps(request_for(args)))
                if args.mode == "upload":
                    self.assertEqual(plan, {"action": "upload", "id": "stories-v1"})
                    continue
                self.assertNotIn(args.id, seen)
                seen.add(args.id)
                archived = load(archives, args.id)["request.json"]
                # Current and historical source versions differ; scripts.replay
                # --history checks the source hashes at the archived Git commits.
                for field in ("git", "source_sha256"):
                    del archived[field], plan[field]
                self.assertEqual(plan, archived)
        self.assertEqual(
            seen, {p.name.removesuffix(".json.gz") for p in archives.glob("*.json.gz")}
        )
