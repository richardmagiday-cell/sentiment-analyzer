"""Command line: train, predict, evaluate and chart."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .data import DOMAINS, load
from .evaluate import cross_domain, cross_validate, metrics
from .pipeline import SentimentModel

DEFAULT_MODEL = Path("models/sentiment.json")


def _domains(arg: str) -> list[str]:
    domains = [d.strip() for d in arg.split(",") if d.strip()]
    unknown = set(domains) - set(DOMAINS)
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown domain(s): {', '.join(sorted(unknown))}")
    return domains


def cmd_train(args) -> int:
    ex = load(args.domains)
    model = SentimentModel(args.model).fit([e.text for e in ex], [e.label for e in ex])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    train_acc = metrics([e.label for e in ex], model.predict([e.text for e in ex])).accuracy
    print(f"trained {args.model} on {len(ex)} sentences ({', '.join(args.domains)}), "
          f"{len(model.vectorizer.vocabulary)} features, training accuracy {train_acc:.1%}")
    print(f"saved to {args.out}")
    return 0


def cmd_predict(args) -> int:
    if not args.model_file.exists():
        print(f"sentiment: {args.model_file} not found; run `sentiment train` first", file=sys.stderr)
        return 1
    model = SentimentModel.load(args.model_file)
    texts = args.text or [line.strip() for line in sys.stdin if line.strip()]
    for text in texts:
        p = model.predict_one(text)
        print(f"{p.label:<8} {p.probability:6.1%} positive   {text}")
        if args.explain:
            for feature, push in p.contributions:
                print(f"           {push:+.2f}  {feature}")
    return 0


def cmd_evaluate(args) -> int:
    ex = load(args.domains)
    print(f"{args.k}-fold cross-validation on {len(ex)} sentences ({', '.join(args.domains)})\n")
    print(f"{'model':<10} {'accuracy':>9}")
    for name in ("majority", "nb", "logreg"):
        mean, std = cross_validate(ex, name, k=args.k)
        print(f"{name:<10} {mean:8.1%}  ± {std:.1%}")
    if len(args.domains) > 1:
        print(f"\nCross-domain accuracy ({args.cross_model}): rows = trained on, columns = tested on")
        table = cross_domain(ex, args.cross_model, args.domains)
        print(f"{'':<8}" + "".join(f"{d:>9}" for d in args.domains))
        for train in args.domains:
            print(f"{train:<8}" + "".join(f"{table[train][test]:>9.1%}" for test in args.domains))
        print("(diagonal cells are cross-validated within the domain)")
    return 0


def cmd_chart(args) -> int:
    from .chart import top_features_chart

    ex = load(args.domains)
    model = SentimentModel(args.model).fit([e.text for e in ex], [e.label for e in ex])
    path = top_features_chart(model, args.out, n=args.n,
                              title=f"Most influential features ({args.model}, {len(ex)} review sentences)")
    print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="sentiment", description="Sentiment analysis from scratch.")
    sub = parser.add_subparsers(dest="command", required=True)
    all_domains = ",".join(DOMAINS)

    t = sub.add_parser("train", help="train a model on the bundled data")
    t.add_argument("--model", choices=["nb", "logreg"], default="logreg")
    t.add_argument("--domains", type=_domains, default=list(DOMAINS), help=f"comma list from {all_domains}")
    t.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    t.set_defaults(func=cmd_train)

    p = sub.add_parser("predict", help="classify sentences (arguments or stdin)")
    p.add_argument("text", nargs="*")
    p.add_argument("--model-file", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--explain", action="store_true", help="show which features drove each prediction")
    p.set_defaults(func=cmd_predict)

    e = sub.add_parser("evaluate", help="cross-validate every model and test cross-domain transfer")
    e.add_argument("--domains", type=_domains, default=list(DOMAINS))
    e.add_argument("--k", type=int, default=5)
    e.add_argument("--cross-model", choices=["nb", "logreg"], default="logreg")
    e.set_defaults(func=cmd_evaluate)

    c = sub.add_parser("chart", help="plot the most influential features")
    c.add_argument("--model", choices=["nb", "logreg"], default="logreg")
    c.add_argument("--domains", type=_domains, default=list(DOMAINS))
    c.add_argument("--n", type=int, default=12)
    c.add_argument("--out", type=Path, default=Path("reports/top_features.png"))
    c.set_defaults(func=cmd_chart)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
