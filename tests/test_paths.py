"""Run the actual shell preflight against disposable, overlapping paths."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import yaml

REPO = Path(__file__).resolve().parents[1]
INPUTS = ("data_root", "reference", "map_dir")


def snapshot(root):
    return {p.relative_to(root): (p.lstat().st_mode, p.read_bytes() if p.is_file() else None)
            for p in root.rglob("*")}


class Isolation(unittest.TestCase):
    def assert_refusal(self, root, job, repo, reason):
        before = snapshot(root)
        result = subprocess.run(
            ["bash", str(REPO/"scripts/verify.sh"), str(repo), "unused"],
            cwd=job, env={**os.environ, "SLURM_JOB_ID":"test-only"},
            capture_output=True, text=True, timeout=20)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(reason, result.stderr)
        self.assertEqual(before, snapshot(root))
        self.assertFalse((job/"tmp").exists())
        self.assertNotIn("Ran ", result.stderr)

    def test_all_roots_both_directions_and_equality(self):
        for name in ("checkout", *INPUTS):
            for relation in ("inside", "contains", "same"):
                with self.subTest(name=name, relation=relation), TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    job = root/"job"
                    protected = {key:root/key for key in ("checkout", *INPUTS)}
                    if relation=="inside":
                        job = protected[name]/"child"
                    elif relation=="contains":
                        protected[name] = job/"child"
                    else:
                        protected[name] = job
                    for path in (job, *protected.values()):
                        path.mkdir(parents=True, exist_ok=True)
                    repo = protected["checkout"]
                    (repo/"src").mkdir()
                    shutil.copyfile(REPO/"src/run_paths.py", repo/"src/run_paths.py")
                    # Exercise realpath on the input, checkout and launch paths.
                    for key, path in protected.items():
                        (root/("alias-"+key)).symlink_to(path, target_is_directory=True)
                    config = {key:str(root/("alias-"+key)) for key in INPUTS}
                    (job/"paths.yml").write_text(yaml.safe_dump(config))
                    alias = root/"launch"
                    alias.symlink_to(job, target_is_directory=True)
                    self.assert_refusal(root, alias, root/"alias-checkout",
                                        "Run directory overlaps "+name)
                    print(f"PASS isolation {name} {relation}: rejected, zero filesystem changes")

    def test_existing_output_link(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            job = root/"job"
            job.mkdir()
            data = root/"data"
            data.mkdir()
            (job/"paths.yml").write_text(yaml.safe_dump({k:str(data) for k in INPUTS}))
            (job/"cache").symlink_to(data, target_is_directory=True)
            self.assert_refusal(root, job, REPO, "Refusing existing output path: cache")
