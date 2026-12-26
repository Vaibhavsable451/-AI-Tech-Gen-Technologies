import unittest

from faq_data import FAQS
from faq_matcher import FAQMatcher, preprocess_text


class FAQMatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.matcher = FAQMatcher(FAQS)

    def test_preprocessing_normalizes_case_and_word_forms(self) -> None:
        self.assertEqual(preprocess_text("Shipping SHIPPED"), "ship ship")

    def test_paraphrased_tracking_question_matches_tracking_faq(self) -> None:
        match = self.matcher.find_match("Where is my package?")

        self.assertIsNotNone(match)
        self.assertEqual(match.question, "How can I track my order?")

    def test_unrelated_question_returns_no_match(self) -> None:
        self.assertIsNone(self.matcher.find_match("Who won the chess tournament?"))


if __name__ == "__main__":
    unittest.main()
