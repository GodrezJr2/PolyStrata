"""tools/send_profile_prompts.py - send a profile corpus to a running server, for a routing trace.

Start the server with `--dump-routing TRACE.bin` added to the run config's "args": every decode window then writes its
routed experts to TRACE.bin (one record per token).  This script sends each prompt of a corpus (the format of
bench/profile_corpus.json: a list of {"d": domain, "p": prompt}) to /v1/chat/completions at temperature 0, one after
another.  Stop the server, then rank the pairs:

    python tools/send_profile_prompts.py bench/profile_corpus_coding.json --port 8092 --api-key KEY
    python tools/make_profile.py TRACE.bin --no-base --n-layer 40 --n-expert 256 --out <pack>/profile-coding.bin

(--n-layer 40 --n-expert 256 are Qwen4-35B-A3B's; see docs/QWEN4_35B.md.)  Only the generated text's routing is
traced; the prompt path does not write records.
"""
import argparse
import json
import sys
import urllib.request


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("corpus")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="local")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--domain", help="only the prompts of this domain (the corpus's \"d\")")
    a = ap.parse_args()
    corpus = json.load(open(a.corpus, encoding="utf-8"))
    rows = [r for r in corpus if a.domain is None or r.get("d") == a.domain]
    headers = {"Content-Type": "application/json"}
    if a.api_key:
        headers["Authorization"] = f"Bearer {a.api_key}"
    for i, r in enumerate(rows):
        body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": r["p"]}],
                           "max_tokens": a.max_tokens, "temperature": 0, "stream": False}).encode()
        req = urllib.request.Request(f"http://{a.host}:{a.port}/v1/chat/completions", body, headers)
        with urllib.request.urlopen(req, timeout=900) as resp:
            usage = json.load(resp).get("usage", {})
        print(f"{i + 1}/{len(rows)} {r.get('d', '')}: {usage.get('completion_tokens', '?')} tokens", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
