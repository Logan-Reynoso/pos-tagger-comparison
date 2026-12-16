# POS Tagger Comparison

The same word can be a noun or a verb. Give two taggers the same tokens, then see when they agree and where they differ from a hand label.

```sh
python3 taggers.py "We record the score."
python3 taggers.py --evaluate
python3 -B -m unittest -v
```

Python 3.11+, no dependencies for the default demo. The contextual demo fits lookup counts by previous token with a lexical fallback and a small modal-verb rule; this is not a production English tagger. Gold matches and model agreement are separate. The miniature invented train and evaluation sets are useful for regression tests, not model rankings. Punctuation counts as a token; agreement measures identical labels, not which tagger is correct. Gold scores use a fixed hand-label convention and are sensitive to legitimate ambiguity. In the earlier group project I prepared samples and built the tokenization and NLTK/Stanford tagging passes. This standalone demo uses new implementations and examples. It does not include the original models, submission, or the teammate's chart parser. The NLTK adapter was verified; the optional Stanford adapter was not run end to end.

## Optional: original pair of tagger families

Install NLTK in a virtual environment and provision the English averaged perceptron,
a Java runtime, and a trusted local Stanford POS Tagger jar and English model.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-optional.txt
python -m nltk.downloader averaged_perceptron_tagger_eng
```

If your network blocks the NLTK download, install the package from the official
NLTK data distribution into a local NLTK data directory and point
`NLTK_DATA` at that directory. Keep the runtime's network protections enabled.
Nothing is fetched by the program or included in the repo. Stanford binaries are not
required for the built-in demo/tests.

```sh
python3 external_taggers.py --jar /path/to/tagger.jar --model /path/to/model.tagger --sentence "We record the score."
python3 external_taggers.py --jar /path/to/tagger.jar --model /path/to/model.tagger --evaluate
```

Both receive the same Toktok tokens for an arbitrary sentence, or the same
fixture token lists for gold evaluation. Output tokens are checked for
identity and order. These adapters do not implement the Stanford model itself.
