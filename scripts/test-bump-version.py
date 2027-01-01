#!/usr/bin/env python3
"""Test version edits with offline, path-only Cargo fixtures."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib
import unittest


class VersionBumpTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.env = dict(os.environ, CARGO_NET_OFFLINE='true', RUSTC_WRAPPER='')
        for name in ['scripts', 'tests']:
            (self.root / name).mkdir()
        shutil.copy(Path(__file__).with_name('bump-version.sh'), self.root / 'scripts')

    def fixture(self, rust, python):
        packages = {'': ('polyvoice', rust), 'python': ('polyvoice-python', python),
                    'fuzz': ('polyvoice-fuzz', '0.0.0'),
                    'polyvoice-asr-sherpa': ('polyvoice-asr-sherpa', '0.10.0')}
        for directory, (name, version) in packages.items():
            folder = self.root / directory
            (folder / 'src').mkdir(parents=True)
            (folder / 'src/lib.rs').touch()
            manifest = f'[package]\nname = "{name}"\nversion = "{version}"\nedition = "2024"\n'
            # Keep the fixture independent even with TMPDIR inside the workspace.
            manifest += '[workspace]\n'
            if directory:
                manifest += '[dependencies]\npolyvoice = { path = ".." }\n'
            (folder / 'Cargo.toml').write_text(manifest)
            subprocess.run(['cargo', 'generate-lockfile', '--offline', '--quiet'],
                           cwd=folder, env=self.env, check=True)
        (self.root / 'python/pyproject.toml').write_text(f'version = "{python}"\n')
        (self.root / 'tests/cli_smoke_test.rs').write_text(f'"polyvoice {rust}"\n')
        (self.root / 'tests/der_baseline.json').write_text(json.dumps({'crate_version': rust}))
        for name in ['CHANGELOG.md', 'python/CHANGELOG.md']:
            (self.root / name).write_text('## [Unreleased]\n\n### Fixed\n\n- Example.\n')

    def bump(self, *args):
        return subprocess.run(['bash', 'scripts/bump-version.sh', *args], cwd=self.root,
                              env=self.env, capture_output=True, text=True)

    def read(self, name):
        return (self.root / name).read_text()

    def check_versions(self, rust, python):
        self.assertEqual(tomllib.loads(self.read('Cargo.toml'))['package']['version'], rust)
        self.assertEqual(tomllib.loads(self.read('python/Cargo.toml'))['package']['version'], python)
        self.assertEqual(tomllib.loads(self.read('python/pyproject.toml'))['version'], python)
        self.assertEqual(self.read('tests/cli_smoke_test.rs'), f'"polyvoice {rust}"\n')
        self.assertEqual(json.loads(self.read('tests/der_baseline.json'))['crate_version'], rust)
        for directory in ['', 'fuzz/', 'polyvoice-asr-sherpa/', 'python/']:
            pkgs = tomllib.loads(self.read(directory + 'Cargo.lock'))['package']
            versions = {pkg['name']: pkg['version'] for pkg in pkgs}
            self.assertEqual(versions['polyvoice'], rust)
            if directory == 'python/':
                self.assertEqual(versions['polyvoice-python'], python)

    def shared_bump(self, old, new):
        self.fixture(old, old)
        result = self.bump(new)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.check_versions(new, new)
        self.assertIn(f'## [{new}]', self.read('CHANGELOG.md'))
        self.assertNotIn('### Changed', self.read('CHANGELOG.md'))
        self.assertIn(f'git tag v{new}', result.stdout)

    def test_stable_to_candidate(self):
        self.shared_bump('0.22.0', '1.0.0-rc.1')

    def test_candidate_to_candidate(self):
        self.shared_bump('1.0.0-rc.1', '1.0.0-rc.2')

    def test_python_prereleases(self):
        self.fixture('1.1.0', '1.0.0')
        for suffix in ['dev.1', 'alpha.1', 'beta.2', 'rc.1', 'RC2']:
            version = f'1.1.0-{suffix}'
            with self.subTest(version=version):
                result = self.bump('--python-only', version)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.check_versions('1.1.0', version)

    def test_rust_accepts_custom_prerelease_and_preserves_sections(self):
        self.fixture('1.1.0', '1.0.0')
        body = '### Added\n\n- One.\n\n### Changed\n\n- Two.\n'
        (self.root / 'CHANGELOG.md').write_text('## [Unreleased]\n\n' + body)
        result = self.bump('--rust-only', '1.2.0-experimental.1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.check_versions('1.2.0-experimental.1', '1.0.0')
        text = self.read('CHANGELOG.md')
        self.assertEqual(text.count('### Changed'), 1)
        self.assertTrue(text.endswith(body))

    def test_rust_only(self):
        self.fixture('1.1.0', '1.0.0')
        changelog = self.read('python/CHANGELOG.md')
        result = self.bump('--rust-only', '1.2.0')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.check_versions('1.2.0', '1.0.0')
        self.assertIn('## [1.2.0]', self.read('CHANGELOG.md'))
        self.assertEqual(changelog, self.read('python/CHANGELOG.md'))
        self.assertNotIn('git tag', result.stdout)

    def test_python_only(self):
        self.fixture('1.1.0', '1.0.0')
        untouched = ['CHANGELOG.md', 'Cargo.lock', 'fuzz/Cargo.lock', 'polyvoice-asr-sherpa/Cargo.lock']
        before = {name: self.read(name) for name in untouched}
        result = self.bump('--python-only', '1.0.1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.check_versions('1.1.0', '1.0.1')
        self.assertIn('## [1.0.1]', self.read('python/CHANGELOG.md'))
        self.assertEqual(before, {name: self.read(name) for name in untouched})
        self.assertNotIn('git tag', result.stdout)

    def test_invalid_arguments_leave_tree_untouched(self):
        self.fixture('1.1.0', '1.0.0')

        def snapshot():
            return {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}

        before = snapshot()
        for args in [(), ('--unknown', '1.0.0'), ('--rust-only',), ('1.0.0', '1.1.0'),
                     ('--python-only', '--rust-only', '1.0.0'), ('v1.0.0',),
                     ('1.0',), ('1.0.0/invalid',), ('01.0.0',), ('1.0.0-rc..1',), ('1.0.0-rc.01',),
                     ('1.2.0-experimental',), ('--python-only', '1.0.1-experimental'),
                     ('--python-only', '1.0.1+bad--local')]:
            with self.subTest(args=args):
                self.assertNotEqual(self.bump(*args).returncode, 0)
                self.assertEqual(before, snapshot())


if __name__ == '__main__':
    unittest.main()
