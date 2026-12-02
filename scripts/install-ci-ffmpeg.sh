#!/bin/sh
# CI/developer tooling only. Build the verified 6.1-series source on both target
# platforms; Ubuntu 22.04's FFmpeg 4.4 lacks -fps_mode and Homebrew changes versions.
# This installs no runtime dependency into the product archive or the user's OS.
set -eu
prefix=$1
case "$(uname -s)" in
  Darwin)
    jobs=$(sysctl -n hw.ncpu)
    export MACOSX_DEPLOYMENT_TARGET=14.0
    ;;
  Linux) jobs=$(getconf _NPROCESSORS_ONLN) ;;
  *) printf 'Unsupported CI FFmpeg build platform\n' >&2; exit 1 ;;
esac
mkdir -p "$prefix"
prefix=$(cd "$prefix" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM
version=6.1.6
sha256=d4fcb164028dd3beee5d92c0ac72e46aac6973c75ea12dc14de07bf8f407370a
archive=$work/source.tar.xz
max_attempts=4
attempt=1
# Four 30-second transfers and three 2-second waits leave time to build in CI.
while :; do
  printf 'Downloading FFmpeg %s source (attempt %s/%s)\n' "$version" "$attempt" "$max_attempts"
  rm -f "$archive"
  if http_status=$(curl --disable --fail --silent --show-error --location \
    --proto '=https' --proto-redir '=https' --connect-timeout 10 --max-time 30 \
    --write-out '%{http_code}' --output "$archive" \
    "https://ffmpeg.org/releases/ffmpeg-$version.tar.xz"); then
    break
  else
    curl_status=$?
  fi
  printf 'FFmpeg source download failed on attempt %s/%s (curl %s, HTTP %s)\n' \
    "$attempt" "$max_attempts" "$curl_status" "$http_status" >&2
  if [ "$attempt" -eq "$max_attempts" ]; then
    exit "$curl_status"
  fi
  # Keep curl's transient HTTP retries and also handle TLS/receive errors.
  case "$curl_status:$http_status" in
    28:*|35:*|56:*|22:408|22:429|22:500|22:502|22:503|22:504|22:522|22:524)
      sleep 2
      attempt=$((attempt + 1))
      ;;
    *) exit "$curl_status" ;;
  esac
done
printf '%s  %s\n' "$sha256" "$archive" | shasum -a 256 -c -
tar -xJf "$archive" -C "$work"
cd "$work/ffmpeg-$version"
./configure --prefix="$prefix" --disable-shared --enable-static --disable-autodetect \
  --enable-zlib --disable-x86asm --disable-doc --disable-debug --disable-ffplay --disable-network
make -j "$jobs"
make install
"$prefix/bin/ffmpeg" -version
"$prefix/bin/ffprobe" -version
