#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case "$(uname -s)" in
  Darwin|Linux) ;;
  *) exit 0 ;;
esac

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT HUP INT TERM
mkdir "$scratch/bin"
cat > "$scratch/bin/curl" <<'SH'
#!/bin/sh
set -eu
while [ "$#" -gt 0 ]; do
  case "$1" in
    --output) archive=$2; shift ;;
  esac
  shift
done
[ ! -e "$archive" ] || exit 99
previous_attempts=$(wc -l < "$CURL_CALLS")
attempt=$((previous_attempts + 1))
printf '%s\n' "$attempt" >> "$CURL_CALLS"
case "$SCENARIO:$attempt" in
  tls-reset:1) status=35; http=000 ;;
  receive-reset:*) status=56; http=200 ;;
  unavailable:1) status=22; http=503 ;;
  missing:*) status=22; http=404 ;;
  certificate:*) status=60; http=000 ;;
  *) status=0; http=200 ;;
esac
printf 'fixture for attempt %s\n' "$attempt" > "$archive"
printf '%s' "$http"
exit "$status"
SH
cat > "$scratch/bin/sleep" <<'SH'
#!/bin/sh
printf '%s\n' "$1" >> "$RETRY_DELAYS"
SH
cat > "$scratch/bin/sysctl" <<'SH'
#!/bin/sh
printf '2\n'
SH
cp "$scratch/bin/sysctl" "$scratch/bin/getconf"
chmod +x "$scratch/bin/"*
export CURL_CALLS="$scratch/calls" RETRY_DELAYS="$scratch/delays"

check_download() {
  scenario=$1
  expected_status=$2
  expected_attempts=$3
  expected_message=$4
  : > "$CURL_CALLS"
  : > "$RETRY_DELAYS"
  status=0
  PATH="$scratch/bin:$PATH" SCENARIO="$scenario" \
    sh scripts/install-ci-ffmpeg.sh "$scratch/prefix" > "$scratch/log" 2>&1 || status=$?
  if [ "$status" -ne "$expected_status" ] ||
    [ "$(wc -l < "$CURL_CALLS")" -ne "$expected_attempts" ] ||
    [ "$(wc -l < "$RETRY_DELAYS")" -ne "$((expected_attempts - 1))" ] ||
    ! grep -Fq "$expected_message" "$scratch/log"; then
    printf 'Unexpected FFmpeg download result for %s (exit %s)\n' "$scenario" "$status" >&2
    cat "$scratch/log" >&2
    exit 1
  fi
}

# The simulated successful transfers reach the real SHA-256 check, which
# rejects the fixture and ends the install without another download.
check_download tls-reset 1 2 'source.tar.xz: FAILED'
check_download unavailable 1 2 'source.tar.xz: FAILED'
check_download receive-reset 56 4 'attempt 4/4 (curl 56, HTTP 200)'
check_download missing 22 1 'attempt 1/4 (curl 22, HTTP 404)'
check_download certificate 60 1 'attempt 1/4 (curl 60, HTTP 000)'
printf 'CI FFmpeg download tests passed\n'
