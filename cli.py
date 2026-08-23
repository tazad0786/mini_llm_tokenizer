import sys
import argparse
from .tokenizer import Tokenizer

def main():
    parser = argparse.ArgumentParser(description="Mini LLM Tokenizer CLI tool")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Train command
    train_parser = subparsers.add_parser("train", help="Train tokenizer model on raw text file")
    train_parser.add_argument("--input", "-i", required=True, help="Input text file path")
    train_parser.add_argument("--output", "-o", required=True, help="Output JSON model file path")
    train_parser.add_argument("--vocab-size", "-v", type=int, default=500, help="Target vocabulary size (default: 500)")

    # Count command
    count_parser = subparsers.add_parser("count", help="Count tokens in string or file")
    count_parser.add_argument("--model", "-m", required=True, help="Path to trained JSON model")
    count_parser.add_argument("--text", "-t", help="Raw string text input")
    count_parser.add_argument("--file", "-f", help="Input file path")

    args = parser.parse_args()

    if args.command == "train":
        with open(args.input, "r", encoding="utf-8") as f:
            text = f.read()
        
        tok = Tokenizer()
        print(f"Training BPE tokenizer on {len(text)} characters (target vocab: {args.vocab_size})...")
        tok.train(text, vocab_size=args.vocab_size, verbose=True)
        tok.save(args.output)
        print(f"Saved tokenizer model to {args.output}")

    elif args.command == "count":
        tok = Tokenizer.load(args.model)
        if args.file:
            with open(args.file, "r", encoding="utf-8") as f:
                content = f.read()
        elif args.text:
            content = args.text
        else:
            content = sys.stdin.read()

        total = tok.count_tokens(content)
        print(f"Token count: {total}")

if __name__ == "__main__":
    main()
