#!/bin/sh
set -eu
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
