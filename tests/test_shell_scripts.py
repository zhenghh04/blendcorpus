"""Regression tests for BlendCorpus shell entry points.

These tests use only the Python standard library and lightweight command stubs;
they do not import the training stack or require MPI.
"""

import gzip
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
FUSION_SCRIPT = REPO_ROOT / "preprocess/fuse_files/fuse_files_parallel.sh"
TOKENIZATION_SCRIPT = REPO_ROOT / "preprocess/tokenization/tokenization.sh"
LAUNCHER_SCRIPT = REPO_ROOT / "utils/launcher.sh"


class ShellScriptRegressionTest(unittest.TestCase):
    def setUp(self):
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary_directory.cleanup)
        self.work = Path(self._temporary_directory.name)
        self.bin = self.work / "bin"
        self.bin.mkdir()
        self._write_executable("barrier.sh", "#!/usr/bin/env bash\nexit 0\n")
        self._install_zstd_fallback()

    def _write_executable(self, name, contents):
        path = self.bin / name
        path.write_text(contents, encoding="utf-8")
        path.chmod(0o755)
        return path

    def _install_zstd_fallback(self):
        """Keep fusion tests executable without hiding the shell runtime path."""
        if shutil.which("zstd") and shutil.which("zstdcat"):
            return
        self._write_executable(
            "zstd",
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "output=''\n"
            "while [[ $# -gt 0 ]]; do\n"
            "  case \"$1\" in\n"
            "    -o) output=\"$2\"; shift 2 ;;\n"
            "    *) shift ;;\n"
            "  esac\n"
            "done\n"
            "if [[ -n \"$output\" ]]; then cat > \"$output\"; else cat; fi\n",
        )
        self._write_executable(
            "zstdcat", "#!/usr/bin/env bash\nset -euo pipefail\ncat -- \"$@\"\n"
        )

    def _environment(self):
        env = os.environ.copy()
        env["PATH"] = f"{self.bin}{os.pathsep}{env['PATH']}"
        env["RANK"] = "0"
        env["WORLD_SIZE"] = "1"
        for name in (
            "PMIX_LOCAL_RANK",
            "PMIX_RANK",
            "PALS_LOCAL_RANKID",
            "PALS_RANKID",
            "PBS_NODEFILE",
            "PALS_LOCAL_SIZE",
            "SLURM_NTASKS",
            "PMI_SIZE",
        ):
            env.pop(name, None)
        return env

    def _run(self, command, **kwargs):
        result = subprocess.run(
            [str(part) for part in command],
            cwd=self.work,
            env=self._environment(),
            text=True,
            capture_output=True,
            timeout=30,
            **kwargs,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"command failed: {command}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        return result

    def _write_jsonl_gzip(self, path, documents):
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            for document in documents:
                stream.write(json.dumps(document) + "\n")

    def test_count_only_discovers_jsonl_gzip(self):
        inputs = self.work / "inputs"
        inputs.mkdir()
        self._write_jsonl_gzip(inputs / "books.jsonl.gz", [{"text": "one"}])

        result = self._run([FUSION_SCRIPT, "--input-dir", inputs, "--dry-run"])

        self.assertIn("files=1 predicted_fused_total=1", result.stdout)

    def test_count_only_matches_fusion_for_zero_byte_inputs(self):
        inputs = self.work / "inputs"
        inputs.mkdir()
        output = self.work / "fused"
        (inputs / "a.jsonl").touch()
        (inputs / "b.jsonl").touch()

        preview = self._run([FUSION_SCRIPT, "--input-dir", inputs, "--dry-run"])
        self._run([FUSION_SCRIPT, "--input-dir", inputs, "--output-dir", output])
        actual = list(output.glob("fused_*.jsonl.zstd"))
        self.assertEqual(len(actual), 1)
        self.assertIn(f"files=2 predicted_fused_total={len(actual)} ", preview.stdout)

    def test_flat_fusion_reads_jsonl_gzip(self):
        inputs = self.work / "inputs"
        inputs.mkdir()
        documents = [{"text": "one"}, {"text": "two\nlines"}]
        self._write_jsonl_gzip(inputs / "books.jsonl.gz", documents)
        output = self.work / "fused"

        self._run([FUSION_SCRIPT, "--input-dir", inputs, "--output-dir", output])

        fused = output / "fused_0001_of_0001.jsonl.zstd"
        self.assertTrue(fused.is_file(), f"missing fused output: {fused}")
        contents = self._run(["zstdcat", fused]).stdout
        self.assertEqual(
            [json.loads(line) for line in contents.splitlines()], documents
        )

    def test_flat_fusion_preserves_record_boundaries_between_gzip_shards(self):
        inputs = self.work / "inputs"
        inputs.mkdir()
        documents = [{"text": "one"}, {"text": "two"}]
        self._write_jsonl_gzip(inputs / "a.jsonl.gz", documents[:1])
        self._write_jsonl_gzip(inputs / "b.jsonl.gz", documents[1:])
        output = self.work / "fused"

        self._run([FUSION_SCRIPT, "--input-dir", inputs, "--output-dir", output])

        fused = output / "fused_0001_of_0001.jsonl.zstd"
        contents = self._run(["zstdcat", fused]).stdout
        self.assertEqual(
            [json.loads(line) for line in contents.splitlines()], documents
        )

    def test_flat_fusion_supports_paths_with_spaces(self):
        inputs = self.work / "book corpus"
        inputs.mkdir()
        documents = [{"text": "one"}]
        self._write_jsonl_gzip(inputs / "book shards.jsonl.gz", documents)
        output = self.work / "fused output"

        self._run([FUSION_SCRIPT, "--input-dir", inputs, "--output-dir", output])

        fused = output / "fused_0001_of_0001.jsonl.zstd"
        contents = self._run(["zstdcat", fused]).stdout
        self.assertEqual(
            [json.loads(line) for line in contents.splitlines()], documents
        )

    def test_flat_fusion_accepts_plain_jsonl(self):
        inputs = self.work / "inputs"
        inputs.mkdir()
        documents = [{"text": "one"}, {"text": "two"}]
        (inputs / "books.jsonl").write_text(
            "".join(json.dumps(document) + "\n" for document in documents),
            encoding="utf-8",
        )
        output = self.work / "fused"

        self._run([FUSION_SCRIPT, "--input-dir", inputs, "--output-dir", output])

        fused = output / "fused_0001_of_0001.jsonl.zstd"
        contents = self._run(["zstdcat", fused]).stdout
        self.assertEqual(
            [json.loads(line) for line in contents.splitlines()], documents
        )

    def test_flat_fusion_waits_for_last_byte_capture(self):
        # A named FIFO can strand its reader if the writer is interrupted.
        self._write_executable("mkfifo", "#!/bin/sh\nexit 93\n")
        real_tail = shutil.which("tail")
        self.assertIsNotNone(real_tail)
        self._write_executable(
            "tail",
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "sleep 0.25\n"
            f"exec {shlex.quote(real_tail)} \"$@\"\n",
        )
        inputs = self.work / "inputs"
        inputs.mkdir()
        documents = [{"text": "one"}, {"text": "two"}]
        (inputs / "a.jsonl").write_text(json.dumps(documents[0]), encoding="utf-8")
        (inputs / "b.jsonl").write_text(json.dumps(documents[1]), encoding="utf-8")
        output = self.work / "fused"

        self._run([FUSION_SCRIPT, "--input-dir", inputs, "--output-dir", output])

        fused = output / "fused_0001_of_0001.jsonl.zstd"
        contents = self._run(["zstdcat", fused]).stdout
        self.assertEqual(
            [json.loads(line) for line in contents.splitlines()], documents
        )

    def test_flat_fusion_ignores_empty_shards_for_record_separation(self):
        inputs = self.work / "inputs"
        inputs.mkdir()
        documents = [{"text": "one"}, {"text": "two"}]
        self._write_jsonl_gzip(inputs / "a.jsonl.gz", [])
        self._write_jsonl_gzip(inputs / "b.jsonl.gz", documents[:1])
        self._write_jsonl_gzip(inputs / "c.jsonl.gz", [])
        self._write_jsonl_gzip(inputs / "d.jsonl.gz", documents[1:])
        self._write_jsonl_gzip(inputs / "e.jsonl.gz", [])
        output = self.work / "fused"

        self._run([FUSION_SCRIPT, "--input-dir", inputs, "--output-dir", output])

        fused = output / "fused_0001_of_0001.jsonl.zstd"
        contents = self._run(["zstdcat", fused]).stdout
        self.assertEqual(
            [json.loads(line) for line in contents.splitlines()], documents
        )

    def test_flat_fusion_cleans_fifo_scratch_directory_on_shell_signal(self):
        scratch = self.work / "scratch"
        scratch.mkdir()
        inputs = self.work / "inputs"
        inputs.mkdir()
        (inputs / "broken.jsonl.gz").write_bytes(b"not gzipped")
        for name in ("gzip", "pigz"):
            self._write_executable(
                name,
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "if [[ \"${1:-}\" == \"-dc\" ]]; then\n"
                "  printf 'injected shell termination\\n' >&2\n"
                "  kill -TERM \"$PPID\"\n"
                "  exit 23\n"
                "fi\n"
                "exit 64\n",
            )
        output = self.work / "fused"

        with mock.patch.dict(os.environ, {"TMPDIR": str(scratch)}):
            result = subprocess.run(
                [str(FUSION_SCRIPT), "--input-dir", str(inputs), "--output-dir", str(output)],
                cwd=self.work,
                env=self._environment(),
                text=True,
                capture_output=True,
                timeout=30,
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("injected shell termination", result.stderr)
        self.assertEqual([path for path in scratch.iterdir() if path.is_dir()], [])

    def test_flat_fusion_empty_shard_after_unterminated_shard(self):
        inputs = self.work / "inputs"
        inputs.mkdir()
        documents = [{"text": "one"}, {"text": "two"}]
        (inputs / "a.jsonl").write_text(json.dumps(documents[0]), encoding="utf-8")
        (inputs / "b.jsonl").write_bytes(b"")
        (inputs / "c.jsonl").write_text(json.dumps(documents[1]), encoding="utf-8")
        output = self.work / "fused"

        self._run([FUSION_SCRIPT, "--input-dir", inputs, "--output-dir", output])

        fused = output / "fused_0001_of_0001.jsonl.zstd"
        contents = self._run(["zstdcat", fused]).stdout
        self.assertEqual(
            [json.loads(line) for line in contents.splitlines()], documents
        )

    def test_flat_fusion_cleans_fifo_scratch_directory_on_stream_failure(self):
        scratch = self.work / "scratch"
        scratch.mkdir()
        inputs = self.work / "inputs"
        inputs.mkdir()
        (inputs / "broken.jsonl.gz").write_bytes(b"not gzipped")
        for name in ("gzip", "pigz"):
            self._write_executable(
                name,
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                "if [[ \"${1:-}\" == \"-dc\" ]]; then\n"
                "  printf 'injected decompressor failure\\n' >&2\n"
                "  exit 23\n"
                "fi\n"
                "exit 64\n",
            )
        output = self.work / "fused"

        with mock.patch.dict(os.environ, {"TMPDIR": str(scratch)}):
            result = subprocess.run(
                [str(FUSION_SCRIPT), "--input-dir", str(inputs), "--output-dir", str(output)],
                cwd=self.work,
                env=self._environment(),
                text=True,
                capture_output=True,
                timeout=30,
            )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("injected decompressor failure", result.stderr)
        self.assertEqual([path for path in scratch.iterdir() if path.is_dir()], [])

    def test_count_only_accepts_jsonl_zst(self):
        inputs = self.work / "inputs"
        inputs.mkdir()
        (inputs / "books.jsonl.zst").write_bytes(b"test placeholder\n")

        result = self._run([FUSION_SCRIPT, "--input-dir", inputs, "--dry-run"])

        self.assertIn("files=1 predicted_fused_total=1", result.stdout)

    def test_subfolder_fusion_preserves_spaced_paths_and_record_boundaries(self):
        inputs = self.work / "inputs"
        subfolder = inputs / "book corpus"
        subfolder.mkdir(parents=True)
        documents = [{"text": "one"}, {"text": "two"}]
        self._write_jsonl_gzip(subfolder / "a shards.jsonl.gz", documents[:1])
        self._write_jsonl_gzip(subfolder / "b shards.jsonl.gz", documents[1:])
        (subfolder / "ignored.json.bak").write_text("not an input\n", encoding="utf-8")
        output = self.work / "fused"

        self._run([FUSION_SCRIPT, "--input-dir", inputs, "--output-dir", output])

        fused = output / "book corpus" / "fused_0001_of_0001.jsonl.zstd"
        contents = self._run(["zstdcat", fused]).stdout
        self.assertEqual(
            [json.loads(line) for line in contents.splitlines()], documents
        )

    @mock.patch.dict(os.environ, {"CAPTURE_FILE": "ambient capture"})
    def test_tokenization_forwards_gpt2_vocabulary_and_merges(self):
        self._write_executable(
            "preprocess_data",
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            "printf '%s\\n' \"$@\" > \"$CAPTURE_FILE\"\n"
            "while [[ $# -gt 0 ]]; do\n"
            "  if [[ \"$1\" == \"--output-prefix\" ]]; then\n"
            "    : > \"${2}_text_document.idx\"\n"
            "    shift 2\n"
            "  else\n"
            "    shift\n"
            "  fi\n"
            "done\n",
        )
        inputs = self.work / "inputs"
        inputs.mkdir()
        (inputs / "books.jsonl").write_text('{"text": "one"}\n', encoding="utf-8")
        tokenizer = self.work / "tokenizer files"
        tokenizer.mkdir()
        vocab = tokenizer / "vocab.json"
        merges = tokenizer / "merges.txt"
        vocab.write_text("{}\n", encoding="utf-8")
        merges.write_text("#version: 0.2\n", encoding="utf-8")
        output = self.work / "tokenized"
        capture = self.work / "arguments.txt"

        with mock.patch.dict(os.environ, {"CAPTURE_FILE": str(capture)}):
            self._run(
                [
                    TOKENIZATION_SCRIPT,
                    "--input-dir",
                    inputs,
                    "--output-dir",
                    output,
                    "--num-workers",
                    "2",
                    "--tokenizer-type",
                    "GPT2BPETokenizer",
                    "--vocab-file",
                    vocab,
                    "--merge-file",
                    merges,
                    "--append-eod",
                    "--seq-length",
                    "128",
                ]
            )

        self.assertTrue((output / "books_text_document.idx").is_file())
        arguments = capture.read_text(encoding="utf-8").splitlines()
        self.assertEqual(
            arguments,
            [
                "--input",
                str(inputs / "books.jsonl"),
                "--json-keys",
                "text",
                "--text-column",
                "text",
                "--tokenizer-type",
                "GPT2BPETokenizer",
                "--tokenizer-model",
                "",
                "--vocab-file",
                str(vocab),
                "--merge-file",
                str(merges),
                "--output-prefix",
                f"{output}/./books",
                "--workers",
                "2",
                "--append-eod",
                "--seq-length",
                "128",
            ],
        )
        self.assertEqual(os.environ["CAPTURE_FILE"], "ambient capture")

    def test_launcher_preserves_empty_arguments_and_spaces(self):
        vocab = self.work / "path with spaces" / "vocab.json"
        code = "import json, sys; print(json.dumps(sys.argv[1:]))"

        result = self._run(
            [
                LAUNCHER_SCRIPT,
                sys.executable,
                "-c",
                code,
                "",
                "--vocab-file",
                vocab,
                "--merge-file",
                "merges.txt",
            ]
        )

        self.assertEqual(
            json.loads(result.stdout.splitlines()[-1]),
            ["", "--vocab-file", str(vocab), "--merge-file", "merges.txt"],
        )


if __name__ == "__main__":
    unittest.main()
