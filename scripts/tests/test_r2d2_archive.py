"""Transport checks using only small synthetic R2D2 archives."""

import importlib.util
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / 'r2d2_archive.py'
SPEC = importlib.util.spec_from_file_location('r2d2_archive', SCRIPT)
archive = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(archive)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / 'run.zip'
        self.files = {'run.json': b'{}', 'checkpoint-5.jls': b'\x00\x01\xff',
                      'attempt-1.log': b'rows', 'attempt-1.progress': b'1\n2\n'}
        archive.write_archive(self.path, self.files)
        with zipfile.ZipFile(self.path) as packaged:
            self.manifest = packaged.read('manifest.json')

    def test_deterministic_round_trip_and_no_overwrite(self):
        second = self.root / 'second.zip'
        archive.write_archive(second, dict(reversed(list(self.files.items()))))
        self.assertEqual(self.path.read_bytes(), second.read_bytes())
        if os.name == 'posix':
            self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        with self.assertRaises(FileExistsError):
            archive.write_archive(self.path, {'run.json': b'new'})
        self.assertEqual(archive.read_archive(self.path), self.files)
        self.assertEqual(set(self.root.iterdir()), {self.path, second})

    def rebuild(self, members):
        with zipfile.ZipFile(self.path, 'w') as packaged:
            for key, data in members:
                packaged.writestr(key, data)

    def test_rejects_noncanonical_paths_on_read_and_write(self):
        for name in ('../run.json', '/run.json', r'folder\run.json', 'nested/run.json',
                     'attempt-0.log', 'checkpoint-03.jls', 'attempt-1.err', 'unrelated'):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    archive.write_archive(self.root / 'invalid.zip', {**self.files, name: b'x'})
                self.rebuild([('manifest.json', self.manifest), *self.files.items(), (name, b'x')])
                with self.assertRaisesRegex(ValueError, 'member'):
                    archive.read_archive(self.path)
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_duplicate_and_nonregular_members(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            self.rebuild([('manifest.json', self.manifest), *self.files.items(), ('run.json', b'{}')])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            archive.read_archive(self.path)
        for mode, compression in ((stat.S_IFLNK, zipfile.ZIP_STORED),
                                  (stat.S_IFIFO, zipfile.ZIP_STORED),
                                  (stat.S_IFREG, zipfile.ZIP_DEFLATED)):
            info = zipfile.ZipInfo('run.json')
            info.external_attr = (mode | 0o600) << 16
            info.compress_type = compression
            members = [(info if k == 'run.json' else k, v) for k, v in self.files.items()]
            self.rebuild([('manifest.json', self.manifest), *members])
            with self.assertRaisesRegex(ValueError, 'regular file'):
                archive.read_archive(self.path)

    def test_manifest_covers_all_data_even_when_zip_crc_is_valid(self):
        for files in ({**self.files, 'run.json': b'changed'}, {'run.json': b'{}'},
                      {**self.files, 'checkpoint-9.jls': b'extra'}):
            self.rebuild([('manifest.json', self.manifest), *files.items()])
            with self.assertRaisesRegex(ValueError, 'manifest'):
                archive.read_archive(self.path)
        self.rebuild(self.files.items())
        with self.assertRaisesRegex(ValueError, 'manifest'):
            archive.read_archive(self.path)

    def test_invalid_zip_and_size_limits_publish_no_files(self):
        with patch.object(archive, 'MAX_BYTES', self.path.stat().st_size - 1):
            with self.assertRaises(ValueError):
                archive.read_archive(self.path)
            with self.assertRaises(ValueError):
                archive.write_archive(self.root / 'oversized.zip', self.files)
        self.assertEqual(list(self.root.iterdir()), [self.path])
        self.path.write_bytes(self.path.read_bytes()[:-10])
        with self.assertRaises(ValueError):
            archive.read_archive(self.path)

    @unittest.skipUnless(os.name == 'posix', 'uses POSIX symlinks')
    def test_archive_path_cannot_be_a_symlink(self):
        alias = self.root / 'alias.zip'
        alias.symlink_to(self.path)
        with self.assertRaises(ValueError):
            archive.read_archive(alias)
        with self.assertRaises(FileExistsError):
            archive.write_archive(alias, self.files)
        self.assertTrue(alias.is_symlink())


if __name__ == '__main__':
    unittest.main()
