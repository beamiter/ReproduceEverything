import contextlib,io,pathlib,sys,tempfile,unittest
from unittest.mock import patch
from freeze_minimal_fit import main
class MinimalFitInputTests(unittest.TestCase):
    def test_rejects_heldout_metadata_before_reading_images_or_creating_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root=pathlib.Path(folder);source=root/'test';source.mkdir();(source/'dataset.toml').write_text('split="test"\ncontrol_contract="dual-target-v1"\n')
            argv=['fit','--teacher-data',str(source),'--dagger-data',str(root/'unread'),'--checkpoint',str(root/'unread-model'),'--output',str(root/'out')]
            with patch.object(sys,'argv',argv),self.assertRaises(ValueError):main()
            self.assertFalse((root/'out').exists())
    def test_refuses_nonempty_output_before_loading_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            root=pathlib.Path(folder);(root/'keep').write_text('preserve')
            argv=['fit','--teacher-data','unread','--dagger-data','unread','--checkpoint','unread','--output',str(root)]
            with patch.object(sys,'argv',argv),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main()
            self.assertEqual((root/'keep').read_text(),'preserve')
if __name__=='__main__':unittest.main()
