"""Exercise baseline selection, release policy and the portable semver probe."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
PUBLISHED = "cb9ec686cf6daca910438cc17868f8efe4722f3a"


class SemverPolicy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "scripts").mkdir()
        (self.root / "src").mkdir()
        (self.root / "base").mkdir()
        shutil.copy(ROOT / "scripts/check-semver.sh", self.root / "scripts")
        shutil.copy(ROOT / "src/lib.rs", self.root / "src")
        self.command("git", r"""
case "$1" in
    tag) printf '%s\n' "$TAGS" ;;
    archive) test "$2" != missing || exit 2; tar -cf - -C base Cargo.toml ;;
    ls-files) printf 'Cargo.toml\0src/lib.rs\0' ;;
    *) exit 2 ;;
esac
""")
        self.command("cargo-semver-checks", "exit 0")
        self.command("cargo", """
echo "$*" >> calls
case "$RESULT" in
    clean) exit 0 ;;
    probe) grep -A1 -Fx '#[doc(hidden)]' "$(dirname "$4")/src/lib.rs" | grep -q '^pub mod vad;' || exit 2 ;;
    failure) exit 2 ;;
esac
echo "requires new major version"
exit 1
""")

    def command(self, name, body):
        path = self.root / name
        path.write_text("#!/bin/sh\n" + body + "\n")
        path.chmod(0o755)

    def check(self, result="clean", version="1.2.1", declared=True, **kwargs):
        manifest = (ROOT / "Cargo.toml").read_text()
        previous = kwargs.pop("previous", "1.2.0")
        base = re.sub(r'^version = .*', f'version = "{previous}"', manifest, count=1, flags=re.M)
        (self.root / "base/Cargo.toml").write_text(base)
        manifest = re.sub(r'^version = .*', f'version = "{version}"', manifest, count=1, flags=re.M)
        (self.root / "Cargo.toml").write_text(manifest)
        (self.root / "CHANGELOG.md").write_text("## [Unreleased]\n" + ("### Breaking\n" if declared else ""))
        env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"],
                   RESULT=result, TAGS="v1.0.0", SEMVER_BASELINE="")
        env.update(kwargs)
        args = ["--probe"] if result == "probe" else []
        return subprocess.run(["bash", "scripts/check-semver.sh", *args], cwd=self.root,
                              capture_output=True, text=True, env=env)

    def test_crates_only_baseline_and_features(self):
        gate = self.check()
        self.assertEqual(gate.returncode, 0, gate.stderr)
        self.assertIn(PUBLISHED, gate.stdout)
        calls = (self.root / "calls").read_text().splitlines()
        self.assertEqual(len(calls), 7)
        self.assertTrue(any(line.endswith("--features infer") for line in calls))
        self.assertTrue(any("--features infer --features vbx" in line for line in calls))
        self.assertTrue(any("--features backend-tract" in line for line in calls))

    def test_latest_stable_tag_or_explicit_revision(self):
        tags = "v2.0.0-rc.1\nv1.2.1\nv1.0.0"
        self.assertIn("baseline: v1.2.1 ", self.check(TAGS=tags).stdout)
        self.assertIn(PUBLISHED, self.check(TAGS="v1.2.0\nv1.1.9\nv1.0.0").stdout)
        self.assertIn("baseline: explicit ", self.check(TAGS=tags, SEMVER_BASELINE="explicit").stdout)

    def test_older_override_skips_only_unbuildable_standalone_infer(self):
        gate = self.check(previous="1.0.0", SEMVER_BASELINE="v1.0.0")
        self.assertEqual(gate.returncode, 0, gate.stderr)
        self.assertIn("byo-infer: skipped", gate.stdout)
        self.assertIn("byo-infer-vbx: skipped", gate.stdout)
        self.assertIn("tract-compat: features", gate.stdout)
        self.assertEqual(len((self.root / "calls").read_text().splitlines()), 5)

    def test_missing_revision_fails_before_checks(self):
        self.assertNotEqual(self.check(SEMVER_BASELINE="missing").returncode, 0)
        self.assertFalse((self.root / "calls").exists())

    def test_break_requires_major_and_changelog(self):
        self.assertEqual(self.check("break").returncode, 1)
        self.assertEqual(self.check("break", "2.0.0", declared=False).returncode, 1)
        self.assertEqual(self.check("break", "2.0.0").returncode, 0)
        self.assertEqual(self.check("failure", "2.0.0").returncode, 2)

    def test_probe(self):
        result = self.check("probe")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("(7/7)", result.stdout)
        self.assertEqual((self.root / "src/lib.rs").read_bytes(), (ROOT / "src/lib.rs").read_bytes())


if __name__ == "__main__":
    unittest.main()
