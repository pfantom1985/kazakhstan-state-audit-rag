#!/bin/sh
set -eu

SOURCE_DIR="/source_chroma"
TARGET_DIR="/runtime_chroma"

if [ ! -d "$SOURCE_DIR" ]; then
    echo "ERROR: source Chroma directory not found: $SOURCE_DIR" >&2
    exit 1
fi

if [ -z "$(find "$SOURCE_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    echo "ERROR: source Chroma directory is empty: $SOURCE_DIR" >&2
    exit 1
fi

mkdir -p "$TARGET_DIR"

if [ -z "$(find "$TARGET_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    echo "Initializing runtime Chroma directory..."
    cp -Rp "$SOURCE_DIR"/. "$TARGET_DIR"/
else
    echo "Runtime Chroma directory already initialized."
fi

exec "$@"
