import argparse
import json
from pathlib import Path

from src.video_processor import build_video_index
from src.retrieval import search_queries


def main():
    parser = argparse.ArgumentParser(description="AI2SEE Stage 1 semantic video retrieval")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Extract frames and build the CLIP index")
    p_index.add_argument("--videos", required=True, type=Path)
    p_index.add_argument("--out", required=True, type=Path)
    p_index.add_argument("--sample-fps", type=float, default=2.0)
    p_index.add_argument("--batch-size", type=int, default=16)

    p_search = sub.add_parser("search", help="Search a saved index using queries.json")
    p_search.add_argument("--index", required=True, type=Path)
    p_search.add_argument("--queries", required=True, type=Path)
    p_search.add_argument("--out", required=True, type=Path)
    p_search.add_argument("--batch-size", type=int, default=16)

    args = parser.parse_args()

    if args.command == "index":
        metrics = build_video_index(
            video_dir=args.videos,
            index_dir=args.out,
            sample_fps=args.sample_fps,
            batch_size=args.batch_size,
        )
        print(json.dumps(metrics, indent=2))
    else:
        results, metrics = search_queries(
            index_dir=args.index,
            queries_path=args.queries,
            output_path=args.out,
            batch_size=args.batch_size,
        )
        print(f"Saved {len(results)} answers to {args.out}")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
