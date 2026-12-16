import json
import subprocess
import sys
import unittest

from taggers import Context, TRAIN, labeled, lexical, row, tokens

class TaggerTests(unittest.TestCase):
    def test_context_switches_role(self):
        model=Context(list(map(labeled,TRAIN)))
        self.assertEqual(model(tokens("we record")),[ "PRP", "VBP"])
        self.assertEqual(model(tokens("a record")),[ "DT", "NN"])
    def test_rejects_bad_alignment(self):
        with self.assertRaises(ValueError):
            row("we agree", lexical, lambda words: ["NN"])
    def test_punctuation_and_contractions(self):
        self.assertEqual(tokens("I don't know!"),["I","don't","know","!"])
    def test_cli_eval_keeps_agreement_separate(self):
        out=json.loads(subprocess.check_output([sys.executable,"taggers.py","--evaluate"]))
        self.assertGreater(out["n_tokens"],0)
        self.assertEqual(out["agreement"]+len(out["disagreements"]),out["n_tokens"])
        self.assertEqual(set(out["gold_matches"]),{"lexical","context"})

class ExternalAdapterTests(unittest.TestCase):
    def test_preserves_token_identity(self):
        from external_taggers import compare
        a=lambda xs: [(x,"NN") for x in xs]
        b=lambda xs: [(x,"VB") for x in xs]
        self.assertEqual(compare(["record"],a,b,gold=["VB"])[0],
                         dict(token="record",nltk="NN",stanford="VB",gold="VB"))
        with self.assertRaisesRegex(ValueError,"unaligned"):
            compare(["record"],a,lambda xs:[("records","NN")])

    def test_real_nltk_if_local_resources_are_available(self):
        try:
            from nltk import pos_tag
            from nltk.tokenize import ToktokTokenizer
            backend = ToktokTokenizer()
            verbs=pos_tag(backend.tokenize("We record the score."))
            nouns=pos_tag(backend.tokenize("The record skips."))
        except (ImportError, LookupError):
            self.skipTest("optional NLTK runtime or local English tagging model not installed")
        self.assertEqual(verbs[1],("record","VBP"))
        self.assertEqual(nouns[1],("record","NN"))
