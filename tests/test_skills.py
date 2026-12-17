import json
import os
import subprocess
import sys
import unittest

from tests.helpers import ROOT


class SkillsTest(unittest.TestCase):
    def test_check_skills_passes(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_skills.py")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_check_skills_catches_problems(self):
        import tempfile

        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "bad-skill"))
        with open(os.path.join(d, "bad-skill", "SKILL.md"), "w") as f:
            f.write("---\nname: other\ndescription: too short\nmodel: x\n---\n\nbody\n")
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "check_skills.py"), d],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        for frag in ("name 'other'", "too short", "Use when", "unsupported frontmatter key", "body has"):
            self.assertIn(frag, r.stdout)

    def test_plugin_manifests_and_templates_are_valid_json(self):
        for p in (".claude-plugin/plugin.json", ".claude-plugin/marketplace.json", "templates/task.kernel.json",
                  "templates/task.layer.json", "templates/task.pipeline.json", "examples/moe-layer-tp/task.json"):
            with open(os.path.join(ROOT, p)) as f:
                json.load(f)
