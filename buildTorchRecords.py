import argparse
from pathlib import Path

from getSpeechSessionBlocks import getSpeechSessionBlocks
from makeTorchRecordsFromSession import makeTorchRecordsFromCompetitionFiles


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert speech competition data into Torch record files."
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        required=True,
        default= "/Users/b_rhee/Desktop/research/speechBCI",
        help="Root directory containing competitionData and derived outputs."
    )
    parser.add_argument(
        "--sessions",
        nargs="+",
        default=None,
        help="Optional subset of session names to process. "
             "Defaults to all sessions returned by getSpeechSessionBlocks."
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        choices=["train", "test", "competitionHoldOut"],
        help="Optional subset of dataset splits to convert. Defaults to all splits."
    )
    parser.add_argument(
        "--data-subdir",
        type=str,
        default="/Users/b_rhee/Desktop/research/speechBCI/speech_decoding_data/competitionData",
        help="Subdirectory under base-dir where session .mat files live."
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="derived/torchRecords",
        help="Subdirectory under base-dir where Torch records will be written."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    block_lists = getSpeechSessionBlocks()

    requested_sessions = set(args.sessions) if args.sessions else None
    requested_splits = args.splits
    data_root = args.base_dir / args.data_subdir
    output_root = args.base_dir / args.output_subdir

    output_root.mkdir(parents=True, exist_ok=True)

    for block_info in block_lists:
        session_name = block_info[0]
        if requested_sessions and session_name not in requested_sessions:
            continue

        session_output_dir = output_root / session_name
        makeTorchRecordsFromCompetitionFiles(
            session_name,
            str(data_root),
            str(session_output_dir),
            splits=requested_splits
        )


if __name__ == "__main__":
    main()
