"""Offline checks for experiment archives, without a simulator or fitting."""

import pathlib
import tempfile
import unittest

from experiment_environment import archive_julia_environment, julia_environment_files


class EnvironmentTests(unittest.TestCase):
    def test_checked_in_environment(self):
        project = pathlib.Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / 'environment'
            (out / 'source').mkdir(parents=True)
            copied = archive_julia_environment(project, out)
            self.assertEqual([p.name for p in copied], ['Project.toml', 'Manifest-v1.12.toml'])
            for p in copied:
                self.assertEqual(p.read_bytes(), (project / p.name).read_bytes())

    def test_prefer_versioned_with_generic_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = pathlib.Path(tmp)
            (project / 'Project.toml').write_text('project')
            (project / 'Manifest.toml').write_text('generic')
            self.assertEqual(julia_environment_files(project)[1].name, 'Manifest.toml')
            (project / 'Manifest-v1.12.toml').write_text('pinned')
            copied = archive_julia_environment(project, project / 'snapshot')
            self.assertEqual(copied[1].read_text(), 'pinned')
            self.assertFalse((project / 'snapshot' / 'Manifest.toml').exists())

    def test_missing_inputs_and_existing_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = pathlib.Path(tmp)
            out = project / 'snapshot'
            (project / 'Project.toml').write_text('project')
            with self.assertRaises(FileNotFoundError):
                archive_julia_environment(project, out)
            self.assertFalse(out.exists())
            out.mkdir()
            (project / 'Manifest-v1.12.toml').write_text('new')
            (out / 'Manifest-v1.12.toml').write_text('prior')
            with self.assertRaises(FileExistsError):
                archive_julia_environment(project, out)
            self.assertFalse((out / 'Project.toml').exists())
            self.assertEqual((out / 'Manifest-v1.12.toml').read_text(), 'prior')
