"""Regression checks for dependency gates; no downloads or lockfile writes."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parent.parent


FAKE_CARGO = """#!/usr/bin/env python3
import os, sys
args = ' '.join(sys.argv[1:])
failure = os.environ['CARGO_TEST_FAILURE']
if (failure == 'all'
    or failure == 'python' and 'python/Cargo.toml' in args
    or failure == 'asr' and '-p polyvoice-asr' in args):
    print('simulated Cargo resolution failure', file=sys.stderr)
    sys.exit(101)
if '--locked' not in sys.argv:
    print('missing --locked', file=sys.stderr)
    sys.exit(102)
if '-i ort' in args:
    print('ort v2.0.0-rc.12')
    print('polyvoice-asr v0.10.0')
    sys.exit(0)
if failure == 'misplaced-root':
    print('other-root v1.0.0')
print('polyvoice v1.1.0')
if 'vad-earshot' in args:
    print('earshot v1.2.0')
if any(flag in args for flag in ['backend-tract', 'pipeline-tract', 'cli-tract']):
    print('tract-onnx v0.23.4')
if any(flag in args for flag in ['native', '--features cli', '--features ffi']):
    print('polyvoice-kernels v0.1.4')
if '-e normal,build' in args:
    if failure == 'invalid-row':
        print('unrecognized entry')
    if failure == 'build-runtime' and '--features infer,clusterer' in args:
        print('tract-core v0.23.4')
    if failure in ('boundary', 'growth', 'second-version', 'older-polyvoice'):
        for i in range(24 if failure == 'growth' else 23):
            print(f'allowed-{i} v1.0.0')
        if failure == 'older-polyvoice':
            print('polyvoice v1.0.0')
        else:
            print('allowed-0 v2.0.0' if failure == 'second-version' else 'allowed-0 v1.0.0 (*)')
    if failure == 'json' and '--features infer,clusterer' in args:
        print('serde_json v1.0.158')
if failure == 'leak':
    print('ort v2.0.0-rc.12')
if '--features infer' in args and failure in ('tract-core', 'ort-sys'):
    print(f'{failure} v1.0.0')
"""


class DependencyChecks(unittest.TestCase):
    def run_gate(self, script, failure):
        with tempfile.TemporaryDirectory() as directory:
            cargo = Path(directory) / "cargo"
            cargo.write_text(FAKE_CARGO)
            cargo.chmod(0o755)
            return subprocess.run(
                ["bash", str(ROOT / "scripts" / script)],
                cwd=ROOT,
                env={**os.environ, "PATH": directory + os.pathsep + os.environ["PATH"],
                     "CARGO_TEST_FAILURE": failure},
                capture_output=True, text=True,
            )

    def test_resolution_failure_is_not_dependency_absence(self):
        for script in ["check-ort-free.sh", "check-zero-deps.sh",
                       "check-standalone-lockfiles.sh", "check-ort-version.sh"]:
            with self.subTest(script=script):
                result = self.run_gate(script, "all")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("simulated Cargo resolution failure", result.stderr)
                self.assertNotIn("OK:", result.stdout)

    def test_stale_python_lockfile_fails_visibly(self):
        for script in ["check-ort-free.sh", "check-zero-deps.sh",
                       "check-standalone-lockfiles.sh"]:
            with self.subTest(script=script):
                result = self.run_gate(script, "python")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("simulated Cargo resolution failure", result.stderr)

    def test_asr_resolution_failure_fails_visibly(self):
        result = self.run_gate("check-zero-deps.sh", "asr")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("simulated Cargo resolution failure", result.stderr)

    def test_forbidden_dependency_is_rejected(self):
        result = self.run_gate("check-ort-free.sh", "leak")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("FAIL: ort leaked", result.stdout)

    def test_core_budget_counts_distinct_package_versions(self):
        gate = self.run_gate("check-zero-deps.sh", "boundary")
        self.assertEqual(gate.returncode, 0, gate.stdout + gate.stderr)
        self.assertIn("23/23", gate.stdout)
        for failure in ("growth", "second-version", "older-polyvoice"):
            with self.subTest(failure=failure):
                gate = self.run_gate("check-zero-deps.sh", failure)
                self.assertNotEqual(gate.returncode, 0)
                self.assertIn("24/23", gate.stdout)

    def test_malformed_graph_cannot_pass_the_budget(self):
        for failure in ("misplaced-root", "invalid-row"):
            with self.subTest(failure=failure):
                gate = self.run_gate("check-zero-deps.sh", failure)
                self.assertNotEqual(gate.returncode, 0)
                self.assertIn("FAIL:", gate.stdout)

    def test_build_edge_cannot_pull_a_runtime_into_the_core(self):
        gate = self.run_gate("check-zero-deps.sh", "build-runtime")
        self.assertNotEqual(gate.returncode, 0)
        self.assertIn("tract-core", gate.stdout)
        self.assertIn("infer,clusterer", gate.stdout)

    def test_optional_dependency_cannot_hide_under_the_budget(self):
        gate = self.run_gate("check-zero-deps.sh", "json")
        self.assertNotEqual(gate.returncode, 0)
        self.assertIn("serde_json", gate.stdout)
        self.assertIn("infer,clusterer", gate.stdout)

    def test_infer_rejects_backend_dependencies(self):
        for package in ("tract-core", "ort-sys"):
            with self.subTest(package=package):
                result = self.run_gate("check-zero-deps.sh", package)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--features infer", result.stdout)
                self.assertIn(f"{package} v1.0.0", result.stdout)


if __name__ == "__main__":
    unittest.main()
