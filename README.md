# mini_llm_tokenizer

A lightweight, zero-dependency Byte-Pair Encoding (BPE) tokenizer implementation written in pure Python.

## Features

- **Byte-level BPE:** Converts raw text to UTF-8 bytes to guarantee lossless handling of arbitrary text and unicode.
- **Regex Split Rules:** Includes GPT-4 style regex pre-tokenization rules.
- **Special Token Support:** Custom token registration (`<|endoftext|>`, `<|im_start|>`, etc.).
- **Persistence:** Save and load trained vocabularies and merge rules as simple JSON models.
- **CLI Tool:** Train models and count tokens directly from the command line.

## Quickstart

### Installation

```bash
pip install -e .
