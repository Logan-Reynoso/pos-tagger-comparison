# POS Tagger Comparison

Why is **record** a verb in “We record songs” but a noun in “A record skips”? Give two part-of-speech taggers the same tokens and see where using context changes the answer.

## Try it

Python 3.11 or newer. No dependencies for the built-in demo.

~~~sh
python3 taggers.py "We record songs."
python3 taggers.py "A record skips."
python3 taggers.py --evaluate
~~~

| Sentence | Word-only tagger | Context tagger |
| --- | --- | --- |
| We record songs. | NN (noun) | VBP (verb) |
| A record skips. | NN (noun) | NN (noun) |

Both columns show the tag for **record**. Agreement isn't accuracy: both taggers can agree and still be wrong. The built-in examples are synthetic, so this is a comparison demo, not an English-language benchmark.

On the original team project, I prepared evaluation samples and worked on tokenization and the NLTK/Stanford comparison. This demo uses its own code and examples. Run **python3 -B -m unittest -v** for the checks. NLTK was verified separately; the optional Stanford adapter was not run end to end.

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
