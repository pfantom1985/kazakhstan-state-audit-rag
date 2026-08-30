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

    args = parser.parse_args()
    build_index(strategy=args.strategy)


if __name__ == "__main__":
    main()