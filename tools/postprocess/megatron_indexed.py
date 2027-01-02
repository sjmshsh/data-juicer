"""Export or verify local Megatron-Core IndexedDataset files."""

import argparse
import json
import sys

from data_juicer.utils.megatron_indexed import (
    MegatronDependencyError,
    MegatronInputValidationError,
    export_megatron_indexed,
    resolve_published_prefix,
    verify_megatron_indexed,
)
from data_juicer.utils.megatron_indexed.source import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_LENGTH,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Publish one sequence per document")
    export.add_argument(
        "--input", dest="input_paths", nargs="+", required=True, help="Ordered local JSONL/Parquet files"
    )
    export.add_argument("--output-dir", required=True, help="Local directory for immutable generations")
    export.add_argument("--prefix", default="data", help="Base filename within a generation (default: data)")
    export.add_argument("--mode", choices=["input_ids", "text"], default="input_ids")
    export.add_argument("--column", help="Input column (defaults to the mode name)")
    export.add_argument("--tokenizer-path", help="Frozen local tokenizer.json, required for text only")
    export.add_argument("--dtype", choices=["int32", "uint16", "auto"], default="int32", help="auto needs a vocabulary")
    export.add_argument("--vocab-size", type=int, help="Exclusive token ID upper bound")
    export.add_argument("--eod-policy", choices=["none", "append", "require_present"], default="none")
    eod = export.add_mutually_exclusive_group()
    eod.add_argument("--eod-token-id", type=int, help="Explicit terminal token ID")
    eod.add_argument("--eod-token", help="Resolve a terminal token with the local text tokenizer")
    export.add_argument("--max-sequence-length", type=int, default=DEFAULT_MAX_LENGTH, help="Token limit including EOD")
    export.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Maximum rows per input batch")

    verify = commands.add_parser("verify", help="Check an immutable prefix or the current generation")
    source = verify.add_mutually_exclusive_group(required=True)
    source.add_argument("--prefix", help="Native path prefix without .bin or .idx")
    source.add_argument("--output-dir", help="Resolve a published generation and check its manifest")
    verify.add_argument("--manifest-path", help="Manifest for digest checks when using --prefix")
    verify.add_argument("--vocab-size", type=int, help="Exclusive token ID upper bound")
    verify.add_argument("--sample-slices", type=int, default=1000, help="Seeded random reads in addition to boundaries")
    verify.add_argument("--seed", type=int, default=41)
    verify.add_argument("--expected-one-seq-per-doc", action="store_true", help="Require boundaries 0 through N")
    args = parser.parse_args(argv)
    if args.command == "verify" and args.output_dir and args.manifest_path:
        parser.error("--manifest-path requires --prefix")
    return args


def main(argv=None):
    options = vars(parse_args(argv))
    command = options.pop("command")
    try:
        if command == "export":
            summary = export_megatron_indexed(**options)
        else:
            output = options.pop("output_dir")
            if output:
                prefix = resolve_published_prefix(output)
                options.update(
                    prefix=prefix,
                    manifest_path=prefix.parent / "generation_manifest.json",
                    expected_one_seq_per_doc=True,
                )
            summary = verify_megatron_indexed(**options)
    except (MegatronInputValidationError, MegatronDependencyError, OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
