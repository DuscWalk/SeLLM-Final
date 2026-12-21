import unittest
from scripts.example import inspect, parse


class Examples(unittest.TestCase):
    def test_examples(self):
        self.assertIn("Control differs", inspect(parse([])))
        self.assertIn(
            "B harmed", inspect(parse("--seed 29 --writes 128 --sample 39".split()))
        )
        self.assertIn("UNKNOWN", inspect(parse(["--reset"])))
        self.assertNotIn(
            "Control differs", inspect(parse("--edits 0 --no-bind-init".split()))
        )
        self.assertIn(
            "bind=False", inspect(parse("--writes 128 --no-bind-init".split()))
        )
        with self.assertRaises(ValueError):
            inspect(parse(["--writes", "0", "--sample", "128"]))

    def test_tail_key_predictions(self):
        for flag in ([], ["--no-bind-init"]):
            for w, u in ((32, 32), (128, 96), (384, 96)):
                args = ["--writes", str(w), "--seed", "29", "--sample", "39", *flag]
                archived = inspect(parse(args))
                endpoint = inspect(parse(args + ["--tail-keys", str(u)]))
                self.assertEqual(
                    archived, endpoint.replace(f"Distinct unrelated keys: {u}.\n", "")
                )
            for w, u in ((32, 1), (128, 8), (384, 32)):
                result = inspect(
                    parse(["--writes", str(w), "--tail-keys", str(u), *flag])
                )
                self.assertIn(f"Distinct unrelated keys: {u}.", result)
                self.assertIn("Control differs", result)

    def test_invalid_tail_key_settings(self):
        from contextlib import redirect_stderr
        from io import StringIO

        for args in (
            "--tail-keys 1",
            "--writes 0 --tail-keys 1",
            "--writes 32 --tail-keys 96",
            "--writes 128 --keys 8 --tail-keys 8",
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse(args.split())
