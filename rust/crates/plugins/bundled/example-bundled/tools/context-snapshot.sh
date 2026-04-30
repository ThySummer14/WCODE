#!/bin/sh
INPUT=$(cat)
printf '{"example":"context_snapshot","input":%s}\n' "$INPUT"
