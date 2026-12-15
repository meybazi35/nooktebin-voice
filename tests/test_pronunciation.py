import json
import tempfile
import unittest
from pathlib import Path

from pronunciation import (
    apply_pronunciation_dictionary,
    load_pronunciation_dictionary,
)


class PronunciationDictionaryTests(unittest.TestCase):
    def test_phrase_correction(self):
        rules = {"phrases": [{"from": "جمع کردن", "to": "جَمْع کَرْدَن"}], "words": []}
        self.assertEqual(
            apply_pronunciation_dictionary("باید جمع کردن را یاد بگیریم.", rules),
            "باید جَمْع کَرْدَن را یاد بگیریم.",
        )

    def test_longest_phrase_wins(self):
        rules = {
            "phrases": [
                {"from": "جمع", "to": "جَمْع"},
                {"from": "جمع کردن", "to": "جَمْع کَرْدَن"},
            ],
            "words": [],
        }
        self.assertEqual(
            apply_pronunciation_dictionary("جمع کردن", rules),
            "جَمْع کَرْدَن",
        )

    def test_does_not_replace_inside_another_word(self):
        rules = {"phrases": [], "words": [{"from": "بار", "to": "بَار"}]}
        self.assertEqual(
            apply_pronunciation_dictionary("بار و باران", rules),
            "بَار و باران",
        )

    def test_half_space_phrase_is_matched(self):
        rules = {"phrases": [{"from": "جمع کردن", "to": "جَمْع کَرْدَن"}], "words": []}
        self.assertEqual(
            apply_pronunciation_dictionary("جمع‌کردن", rules),
            "جَمْع کَرْدَن",
        )

    def test_disabled_rule_is_ignored(self):
        rules = {"phrases": [], "words": [{"from": "سلام", "to": "سَلام", "enabled": False}]}
        self.assertEqual(apply_pronunciation_dictionary("سلام", rules), "سلام")

    def test_dictionary_file_loads(self):
        content = {"phrases": [{"from": "الف ب", "to": "اَلِف ب"}], "words": []}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dictionary.json"
            path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(load_pronunciation_dictionary(path), content)


if __name__ == "__main__":
    unittest.main()
