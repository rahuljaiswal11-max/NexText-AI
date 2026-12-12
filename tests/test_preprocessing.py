
import unittest

from src.preprocessing import clean_text


class TestTextPreprocessing(unittest.TestCase):

    # Test 1: Lowercase conversion
    def test_lowercase(self):
        result = clean_text("HELLO RAHUL")
        self.assertEqual(result, "hello rahul")

    # Test 2: Multiple spaces
    def test_multiple_spaces(self):
        result = clean_text("Hello       AI")
        self.assertEqual(result, "hello ai")

    # Test 3: Punctuation preservation
    def test_punctuation(self):
        result = clean_text("HELLO!!!")
        self.assertEqual(result, "hello!!!")

    # Test 4: Empty string
    def test_empty_string(self):
        result = clean_text("")
        self.assertEqual(result, "")

    # Test 5: Invalid input
    def test_invalid_input(self):
        with self.assertRaises(TypeError):
            clean_text(123)

    # Test 6: Tabs and newlines
    def test_tabs_and_newlines(self):
        result = clean_text("Hello\n\nRahul\tAI")
        self.assertEqual(result, "hello rahul ai")

    # Test 7: Whitespace-only input
    def test_whitespace_only(self):
        result = clean_text("       ")
        self.assertEqual(result, "")


if __name__ == "__main__":
    unittest.main()
