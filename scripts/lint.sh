#!/bin/sh
set -eu
python -m ruff check src tests
python -m ruff format --check src tests
