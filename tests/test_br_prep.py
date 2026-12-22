"""B-R preprocessing with synthetic rows, a character codec and local volumes."""

from contextlib import chdir, redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from gdnlab.corpus import EOS, bucket, canonical, digest
from scripts import (
    cloud,
    cloud_prep,
    prepare_br_data as data,
    prepare_br_external as ext,
)


class FetchTests(unittest.TestCase):
    def fetch(self, root, *names, weights=True):
        payloads = {"request.json": b"{}", "result.json": b"{}", "events.jsonl": b""}
        payloads.update({name: name.encode() for name in names})
        files = {
            name: dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
            for name, raw in payloads.items()
        }
        payloads["files.json"] = canonical(files)
        volume = Mock()
        volume.read_file.side_effect = lambda path: [
            payloads[path.removeprefix("job/")]
        ]
        return cloud.fetch(volume, "job", weights=weights, base=root)

    def test_resume_and_continuation(self):
        names = ("a_1.resume.pt", "a_1.resume.prev.pt", "a_1.from-1221.jsonl")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fetch(root, *names, weights=False)
            self.assertEqual(list(root.glob("job/*.pt")), [])
            self.assertTrue((root / "job" / names[-1]).is_file())
            self.fetch(root, *names)
            for name in names:
                self.assertEqual((root / "job" / name).read_bytes(), name.encode())

    def test_bad_names(self):
        for name in (
            "../bad.pt",
            ".hidden.pt",
            "a.b.c.pt",
            "bad.exe",
            "a.from-.jsonl",
            "a.from-1.pt",
            "a.resume.prev.prev.pt",
        ):
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "unexpected artifact name"):
                    self.fetch(Path(tmp), name, weights=False)


class Codec:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        offsets = [(i, i + 1) for i in range(len(text))]
        if text == "bad end":
            offsets[2:4] = [(2, 4)]  # one token spans the final word's leading space
        return SimpleNamespace(ids=[ord(text[i]) for i, _ in offsets], offsets=offsets)

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(map(chr, ids))


def key(text):
    return sha256(text.encode()).hexdigest()


def tables():
    shared = [" = Same =\r\n", "Line", " = = Sub = = \n", "More\n"]
    return dict(
        wikitext2=[*shared, " = Second =\n", "Last"],
        wikitext103=[" = First =\n", "Start", *shared],
        lambada=[{"text": "café end"}, {"text": "bad end"}],
        pg19=[
            dict(url="one", text="a" * 8193),
            dict(url="one", text="b" * 8193),
            dict(url="two", text="a" * 8193),
            dict(url="three", text="c" * 8192),
        ],
        qasper=[
            dict(
                id="p1",
                title=None,
                abstract=None,
                qas="ignored",
                full_text=dict(
                    section_name=[None, "Intro"],
                    paragraphs=[[None, b"Start"], ["x" * 8193]],
                ),
            ),
            dict(
                id="p2",
                title="Paper",
                abstract=b" Abstract ",
                qas="ignored",
                full_text=[dict(section_name=None, paragraphs=["y" * 8193])],
            ),
        ],
    )


class ExternalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "external"
        self.manifest, self.files = ext.build_external(tables(), Codec())
        ext.write_external(self.root, self.manifest, self.files)
        self.subsets = self.manifest["subsets"]

    def index(self, name):
        return [
            json.loads(line)
            for line in (self.root / f"{name}.jsonl").read_bytes().splitlines()
        ]

    def test_saved_views_and_wiki_titles(self):
        self.assertEqual(
            (self.root / "external.json").read_bytes(), canonical(self.manifest)
        )
        self.assertEqual(
            self.manifest["encoding_sha256"],
            sha256(canonical(self.subsets)).hexdigest(),
        )
        for name, info in self.subsets.items():
            for field in ("binary", "index"):
                entry = info[field]
                path = self.root / entry["file"]
                self.assertEqual(
                    (path.stat().st_size, digest(path)),
                    (entry["bytes"], entry["sha256"]),
                )
        shared = key("= Same =\nLine\n = = Sub = = \nMore")
        self.assertEqual(self.manifest["wikitext_intersection"], [shared])
        self.assertEqual(self.manifest["wikitext_intersection_count"], 1)
        for name, expected in [
            ("wikitext2", [shared, key("= Second =\nLast")]),
            ("wikitext103", [key("= First =\nStart"), shared]),
        ]:
            entries = self.index(name)
            self.assertEqual([e["doc_id"] for e in entries], expected)
            stream = np.fromfile(self.root / f"{name}.bin", dtype="<u2")
            self.assertEqual(stream[entries[1]["separator"]], EOS)
            self.assertEqual(entries[0]["end"] + 1, entries[1]["start"])
        with self.assertRaises(FileExistsError):
            ext.write_external(self.root, self.manifest, self.files)

    def test_lambada_offsets(self):
        good, bad = self.index("lambada")
        self.assertEqual(
            (
                good["continuation_char"],
                good["continuation_byte"],
                good["continuation_start"],
            ),
            (4, 5, 4),
        )
        self.assertIsNone(good["ambiguity"])
        self.assertIsNone(bad["continuation_start"])
        self.assertEqual(bad["ambiguity"], "cross_boundary")
        info = self.subsets["lambada"]
        self.assertEqual(
            (
                info["covered"],
                info["ambiguous"],
                info["coverage"],
                info["target_tokens"],
            ),
            (1, 1, 0.5, 4),
        )
        self.assertIn(key("bad end"), self.manifest["ids"])

    def test_pg19_dedup_and_threshold(self):
        info = self.subsets["pg19"]
        self.assertEqual(
            info["filters"], dict(duplicate_source=1, duplicate_content=1, too_short=1)
        )
        self.assertEqual(
            (info["eligible"], info["documents"], info["passed"]), (1, 1, False)
        )
        self.assertEqual(self.index("pg19")[0]["doc_id"], key("a" * 8193))
        for text in ("b" * 8193, "c" * 8192):
            self.assertIn(key(text), self.manifest["ids"])

    def test_qasper_forms_nulls_and_no_qa(self):
        expected = {
            "p1": "Start\nIntro\n" + "x" * 8193,
            "p2": "Paper\nAbstract\n" + "y" * 8193,
        }
        stream = np.fromfile(self.root / "qasper.bin", dtype="<u2")
        self.assertEqual(
            {
                e["source_id"]: Codec().decode(stream[e["start"] : e["end"]])
                for e in self.index("qasper")
            },
            expected,
        )
        for bad in (False, 0, [], {}):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "expected text"),
            ):
                row = tables()["qasper"][0]
                row["full_text"]["section_name"][0] = bad
                ext._paper(row)


class PrepTests(unittest.TestCase):
    def test_dry_run_is_offline(self):
        out = io.StringIO()
        with (
            TemporaryDirectory() as tmp,
            chdir(tmp),
            redirect_stdout(out),
            patch.dict(sys.modules, {"modal": None, "huggingface_hub": None}),
            patch("socket.socket.connect", side_effect=AssertionError("network")),
            patch.object(
                cloud_prep, "execute", side_effect=AssertionError("paid path")
            ),
        ):
            self.assertEqual(cloud_prep.main(["--id", "prep-br-dry"]), 0)
            self.assertEqual(list(Path.cwd().iterdir()), [])
        plan = json.loads(out.getvalue())
        self.assertTrue(plan["dry_run"])
        self.assertEqual(
            (plan["id"], plan["seconds"], plan["output_dir"]),
            ("prep-br-dry", 2400, "fineweb-edu"),
        )
        self.assertEqual(
            (plan["cpu"], plan["memory_mib"], plan["gpu"]), (4, 8192, None)
        )
        self.assertEqual(
            (plan["tokenizer_files"], plan["external_files"], plan["fineweb_files"]),
            (3, 5, 2),
        )
        self.assertEqual(
            set(plan["packages"]), {"numpy", "pyarrow", "tokenizers", "huggingface-hub"}
        )
        self.assertNotRegex(
            out.getvalue().lower(),
            r"profile|account|secret|credential|modal|/home/|https?://",
        )

    def test_invalid_options(self):
        for opt in (
            "--seconds 0",
            "--seconds 3601",
            "--hourly nan",
            "--hourly -1",
            "--output-dir /exp",
            "--output-dir a/../b",
            "--output-dir .",
            "--id x",
            "--id .bad",
        ):
            with (
                self.subTest(opt=opt),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                cloud_prep.cli(["--id", "dry", *opt.split()])

    def test_local_worker_order_cleanup_and_report(self):
        codec = Codec()
        volume = Mock()
        req = cloud_prep.request_for(
            cloud_prep.cli(["--id", "dry", "--output-dir", "br/data"])
        )
        docs = {}
        for i in range(1000):
            text = f"{i} " + "é" * 200
            docs.setdefault(bucket(key(text)), text)
            if len(docs) == 3:
                break
        calls = []

        def download(*, repo_id, repo_type, revision, filename, local_dir, token):
            self.assertFalse(token)
            self.assertEqual(local_dir, source / revision)
            if revision == data.SOURCE_REVISION:
                self.assertFalse(list(source.glob("**/test*/**/*.parquet")))
                for spec in ext.SOURCES.values():
                    self.assertFalse((source / spec["revision"]).exists())
            path = local_dir / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            calls.append((repo_type, revision, filename))

        def external(src, output, tok, info):
            self.assertIs(tok, codec)
            manifest, files = ext.build_external(tables(), tok)
            ext.write_external(output, manifest, files)
            return manifest

        def fineweb(src, external_path, output, tok, info):
            self.assertIs(tok, codec)
            return data.build_corpus(
                docs.values(),
                tok,
                output,
                exclude_ids=json.loads(external_path.read_bytes())["ids"],
                targets={split: 1 for split in docs},
                shard_bytes=128,
            )

        with (
            TemporaryDirectory() as tmp,
            patch.dict(
                sys.modules,
                {"huggingface_hub": SimpleNamespace(hf_hub_download=download)},
            ),
            patch.object(cloud_prep, "version", return_value="1.2.3"),
            patch.object(data, "load_tokenizer", return_value=(codec, {})),
            patch.object(ext, "prepare", external),
            patch.object(data, "prepare", fineweb),
        ):
            mount, source = Path(tmp) / "exp", Path(tmp) / "src"
            volume.commit.side_effect = lambda: self.assertFalse(source.exists())
            report = cloud_prep.run(req, volume, mount=mount, source=source)
            volume.commit.assert_called_once_with()
            self.assertEqual(
                calls,
                [
                    *(
                        ("model", data.TOKENIZER_REVISION, f)
                        for f in data.TOKENIZER_FILES
                    ),
                    *(
                        ("dataset", s["revision"], s["path"])
                        for s in ext.SOURCES.values()
                    ),
                    *(("dataset", data.SOURCE_REVISION, f) for f in data.SOURCES),
                ],
            )
            output = mount / req["output_dir"]
            self.assertEqual(
                report["volume_bytes"],
                sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
            )
            self.assertEqual(
                report["manifest"], json.loads((output / "manifest.json").read_bytes())
            )
            self.assertEqual(report["samples"], {s: t[:160] for s, t in docs.items()})
            self.assertEqual(
                report["tokens_per_byte"],
                {s: len(t) / len(t.encode()) for s, t in docs.items()},
            )
            self.assertEqual(report["versions"]["tokenizers"], "1.2.3")
            self.assertEqual(report["external"]["wikitext_intersection_count"], 1)
            self.assertIn("commit", report["step_seconds"])
            with self.assertRaises(FileExistsError):
                cloud_prep.run(req, volume, mount=mount, source=source)
            self.assertEqual(len(calls), 10)
            self.assertFalse(source.exists())

    def test_failed_download_cleans_source_without_commit(self):
        volume = Mock()
        with (
            TemporaryDirectory() as tmp,
            patch.object(cloud_prep, "version", return_value="1.2.3"),
            patch.object(cloud_prep, "_download", side_effect=OSError("offline")),
        ):
            source = Path(tmp) / "src"
            with self.assertRaisesRegex(OSError, "offline"):
                cloud_prep.run(
                    {"output_dir": "br"}, volume, mount=Path(tmp), source=source
                )
            self.assertFalse(source.exists())
            volume.commit.assert_not_called()
