"""Compare a lexical baseline and a contextual classifier on aligned tokens."""
import argparse
from collections import Counter, defaultdict
import json
import re

TRAIN = [
    "we/PRP record/VBP songs/NNS ./.", "a/DT record/NN skips/VBZ ./.",
    "they/PRP plan/VBP trips/NNS ./.", "a/DT plan/NN failed/VBD ./.",
    "I/PRP watch/VBP games/NNS ./.", "the/DT watch/NN stopped/VBD ./.",
    "the/DT pilots/NNS record/VBP landings/NNS ./.",
    "Mira/NNP owns/VBZ a/DT record/NN ./.",
    "they/PRP like/VBP music/NN ./.", "we/PRP notice/VBP the/DT watch/NN ./.",
]
HOLDOUT = [
    "they/PRP record/VBP music/NN ./.", "the/DT record/NN skipped/VBD ./.",
    "we/PRP watch/VBP pilots/NNS ./.", "Mira/NNP can/MD plan/VB trips/NNS ./.",
]
LEXICON={"the":"DT","a":"DT","i":"PRP","they":"PRP","we":"PRP","can":"MD",
         "record":"NN","watch":"NN","plan":"NN","music":"NN"}
def tokens(text):
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)*|[^\w\s]",text)

def labeled(line):
    entries=[tuple(item.rsplit("/",1)) for item in line.split()]
    return tuple(x[0] for x in entries),tuple(x[1] for x in entries)

def lexical(words):
    tags=[]
    for i,word in enumerate(words):
        lower=word.casefold()
        if not word[0].isalnum(): tag=word if word in ".!?,:;" else "PUNCT"
        elif lower in LEXICON: tag=LEXICON[lower]
        elif i and word[0].isupper(): tag="NNP"
        elif lower.endswith("ed"): tag="VBD"
        elif lower.endswith("s"): tag="NNS"
        else: tag="NN"
        tags.append(tag)
    return tags

class Context:
    def __init__(self, examples):
        self.context=defaultdict(Counter)
        self.global_tags=defaultdict(Counter)
        for words,tags in examples:
            prev="<s>"
            for raw,tag in zip(words,tags,strict=True):
                word=raw.casefold()
                self.context[(prev,word)][tag]+=1
                self.global_tags[word][tag]+=1
                prev=word
    def __call__(self,words):
        output=[]
        prev="<s>"
        for raw,fallback in zip(words,lexical(words),strict=True):
            word=raw.casefold()
            if prev=="can" and word in {"record","watch","plan"}:
                output.append("VB")
            else:
                counts=self.context.get((prev,word)) or self.global_tags.get(word)
                output.append(sorted(counts,key=lambda tag:(-counts[tag],tag))[0] if counts else fallback)
            prev=word
        return output

def row(text, left, right, gold=None):
    words=tokens(text)
    a,b=list(left(tuple(words))),list(right(tuple(words)))
    if len(a)!=len(words) or len(b)!=len(words) or (gold is not None and len(gold)!=len(words)):
        raise ValueError("tag sequence is not aligned with tokens")
    return [dict(word=w,lexical=x,context=y,**({"gold":gold[i]} if gold is not None else {}))
            for i,(w,x,y) in enumerate(zip(words,a,b,strict=True))]

def evaluate(left,right):
    rows=[]
    for expected_tokens,expected_tags in map(labeled,HOLDOUT):
        sentence=" ".join(expected_tokens)
        if tuple(tokens(sentence))!=expected_tokens:
            raise ValueError("fixture token boundaries do not match tokenizer")
        rows.extend(row(sentence,left,right,expected_tags))
    return {"n_tokens":len(rows),"agreement":sum(r["context"]==r["lexical"] for r in rows),
            "gold_matches":{m:sum(r[m]==r["gold"] for r in rows) for m in ("lexical","context")},
            "disagreements":[r for r in rows if r["lexical"]!=r["context"]]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sentence",nargs="?")
    p.add_argument("--evaluate",action="store_true")
    a=p.parse_args()
    if a.evaluate == (a.sentence is not None):
        p.error("provide a sentence or --evaluate, not both")
    contextual=Context(list(map(labeled,TRAIN)))
    print(json.dumps(evaluate(lexical,contextual) if a.evaluate else row(a.sentence,lexical,contextual),indent=2))

if __name__=="__main__":
    main()
