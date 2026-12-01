import argparse

from rag.index import build_index


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Chroma index for Kazakhstan state audit corpus."
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="structure_aware",
        choices=["fixed_size", "structure_aware"],
        help="Стратегия чанкинга для индексации.",
    )
    parser.add_argument(
        "--if-missing",
        action="store_true",
        help="Не пересобирать коллекцию, если в ней уже есть чанки.",
    )

    args = parser.parse_args()
    build_index(strategy=args.strategy, if_missing=args.if_missing)


if __name__ == "__main__":
    main()