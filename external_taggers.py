"""Compare NLTK and Stanford POS tags (bring local pretrained resources)."""
import argparse
import json
from pathlib import Path

from taggers import HOLDOUT, labeled

def compare(tokens, *taggers, gold=None):
    outputs=[]
    for tagger in taggers:
        pairs=list(tagger(list(tokens)))
        if [word for word,_ in pairs] != list(tokens):
            raise ValueError("tagger returned changed or unaligned tokens")
        outputs.append([tag for _,tag in pairs])
    if gold is not None and len(gold)!=len(tokens):
        raise ValueError("reference tags are unaligned")
    return [dict(token=token,nltk=a,stanford=b,**({"gold":gold[i]} if gold is not None else {}))
            for i,(token,a,b) in enumerate(zip(tokens,*outputs,strict=True))]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jar",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--sentence")
    modes.add_argument("--evaluate",action="store_true")
    args=p.parse_args()
    if not args.jar.is_file() or not args.model.is_file():
        p.error("--jar and --model must be existing trusted local files")
    try:
        import nltk
        from nltk.tokenize import ToktokTokenizer
        from nltk.tag import StanfordPOSTagger
        tagger=StanfordPOSTagger(str(args.model.resolve()),str(args.jar.resolve()))
        tokenizer=ToktokTokenizer()
        if args.evaluate:
            rows=[]
            for words,gold in map(labeled,HOLDOUT):
                tokens=tokenizer.tokenize(" ".join(words))
                if tokens != list(words):
                    raise ValueError("Toktok token boundaries differ from gold fixture")
                rows.extend(compare(tokens,nltk.pos_tag,tagger.tag,gold=gold))
            out={"n_tokens":len(rows),
                 "agreement":sum(r["nltk"]==r["stanford"] for r in rows),
                 "gold_matches":{engine:sum(r[engine]==r["gold"] for r in rows)
                                 for engine in ("nltk","stanford")},
                 "tokens":rows}
        else:
            out=compare(tokenizer.tokenize(args.sentence),nltk.pos_tag,tagger.tag)
    except (ImportError,LookupError,OSError,ValueError) as e:
        p.error(f"local backend unavailable: {e}")
    print(json.dumps(out,indent=2))

if __name__=="__main__":
    main()
