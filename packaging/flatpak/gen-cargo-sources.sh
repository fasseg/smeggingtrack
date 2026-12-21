#!/usr/bin/env bash
# Generate flatpak-builder sources for an offline cargo build from Cargo.lock.
# Usage: gen-cargo-sources.sh [Cargo.lock] [output.json]
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
lock="${1:-$here/../../Cargo.lock}"
out="${2:-$here/cargo-sources.json}"
registry='registry+https://github.com/rust-lang/crates.io-index'

command -v jq >/dev/null || { echo "jq is required" >&2; exit 1; }
[[ -f "$lock" ]] || { echo "no such file: $lock" >&2; exit 1; }

# One TSV line per [[package]]: name, version, source, checksum.
packages="$(awk '
  function flush() { if (name != "") print name "\t" version "\t" source "\t" checksum; name = version = source = checksum = "" }
  /^\[\[package\]\]/ { flush(); next }
  /^name = /     { gsub(/^name = "|"$/, "");     name = $0 }
  /^version = /  { gsub(/^version = "|"$/, "");  version = $0 }
  /^source = /   { gsub(/^source = "|"$/, "");   source = $0 }
  /^checksum = / { gsub(/^checksum = "|"$/, ""); checksum = $0 }
  END { flush() }
' "$lock")"

if grep -qP '\tgit\+' <<<"$packages"; then
    echo "git dependencies are not supported:" >&2
    grep -P '\tgit\+' <<<"$packages" | cut -f1,3 >&2
    exit 1
fi
if awk -F'\t' -v r="$registry" '$3 != "" && $3 != r { bad = 1 } END { exit !bad }' <<<"$packages"; then
    echo "unsupported package source in $lock" >&2
    exit 1
fi
if awk -F'\t' -v r="$registry" '$3 == r && $4 == "" { bad = 1 } END { exit !bad }' <<<"$packages"; then
    echo "registry package without checksum in $lock" >&2
    exit 1
fi

awk -F'\t' -v r="$registry" '$3 == r' <<<"$packages" | jq -R -s '
  [ split("\n")[] | select(length > 0) | split("\t") as [$n, $v, $s, $c] |
    { type: "archive", "archive-type": "tar-gzip", "strip-components": 1,
      url: "https://static.crates.io/crates/\($n)/\($n)-\($v).crate",
      sha256: $c, dest: "cargo/vendor/\($n)-\($v)" },
    { type: "inline", contents: ({ package: $c, files: {} } | tojson),
      dest: "cargo/vendor/\($n)-\($v)", "dest-filename": ".cargo-checksum.json" }
  ] + [
    { type: "inline",
      contents: "[source.vendored-sources]\ndirectory = \"cargo/vendor\"\n\n[source.crates-io]\nreplace-with = \"vendored-sources\"\n",
      dest: "cargo", "dest-filename": "config.toml" }
  ]' > "$out"

count="$(jq '[.[] | select(.type == "archive")] | length' "$out")"
expected="$(awk -F'\t' -v r="$registry" '$3 == r' <<<"$packages" | wc -l)"
[[ "$count" -eq "$expected" ]] || { echo "mismatch: $count archives vs $expected registry packages" >&2; exit 1; }
echo "wrote $out ($count crates)"
