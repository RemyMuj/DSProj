#!/bin/bash

GREP_OPTIONS=''

cookiejar=$(mktemp cookies.XXXXXXXXXX)
netrc=$(mktemp netrc.XXXXXXXXXX)
chmod 0600 "$cookiejar" "$netrc"
function finish {
  rm -rf "$cookiejar" "$netrc"
}

trap finish EXIT
WGETRC="$wgetrc"

prompt_credentials() {
  echo "Enter your Earthdata Login or other provider supplied credentials"
  read -p "Username: " username
  read -s -p "Password: " password
  echo "machine urs.earthdata.nasa.gov login $username password $password" >>$netrc
  echo
}

exit_with_error() {
  echo
  echo "Unable to Retrieve Data"
  echo
  echo $1
  echo
  echo "https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180314.L3b.DAY.SST.nc"
  echo
  exit 1
}

prompt_credentials
detect_app_approval() {
  approved=$(curl -s -b "$cookiejar" -c "$cookiejar" -L --max-redirs 5 --netrc-file "$netrc" https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180314.L3b.DAY.SST.nc -w '\n%{http_code}' | tail -1)
  if [ "$approved" -ne "200" ] && [ "$approved" -ne "301" ] && [ "$approved" -ne "302" ]; then
    # User didn't approve the app. Direct users to approve the app in URS
    exit_with_error "Please ensure that you have authorized the remote application by visiting the link below "
  fi
}

setup_auth_curl() {
  # Firstly, check if it require URS authentication
  status=$(curl -s -z "$(date)" -w '\n%{http_code}' https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180314.L3b.DAY.SST.nc | tail -1)
  if [[ "$status" -ne "200" && "$status" -ne "304" ]]; then
    # URS authentication is required. Now further check if the application/remote service is approved.
    detect_app_approval
  fi
}

setup_auth_wget() {
  # The safest way to auth via curl is netrc. Note: there's no checking or feedback
  # if login is unsuccessful
  touch ~/.netrc
  chmod 0600 ~/.netrc
  credentials=$(grep 'machine urs.earthdata.nasa.gov' ~/.netrc)
  if [ -z "$credentials" ]; then
    cat "$netrc" >>~/.netrc
  fi
}

fetch_urls() {
  if command -v curl >/dev/null 2>&1; then
    setup_auth_curl
    while read -r line; do
      # Get everything after the last '/'
      filename="${line##*/}"

      # Strip everything after '?'
      stripped_query_params="${filename%%\?*}"

      curl -f -b "$cookiejar" -c "$cookiejar" -L --netrc-file "$netrc" -g -o $stripped_query_params -- $line && echo || exit_with_error "Command failed with error. Please retrieve the data manually."
    done
  elif command -v wget >/dev/null 2>&1; then
    # We can't use wget to poke provider server to get info whether or not URS was integrated without download at least one of the files.
    echo
    echo "WARNING: Can't find curl, use wget instead."
    echo "WARNING: Script may not correctly identify Earthdata Login integrations."
    echo
    setup_auth_wget
    while read -r line; do
      # Get everything after the last '/'
      filename="${line##*/}"

      # Strip everything after '?'
      stripped_query_params="${filename%%\?*}"

      wget --load-cookies "$cookiejar" --save-cookies "$cookiejar" --output-document $stripped_query_params --keep-session-cookies -- $line && echo || exit_with_error "Command failed with error. Please retrieve the data manually."
    done
  else
    exit_with_error "Error: Could not find a command-line downloader.  Please install curl or wget"
  fi
}

fetch_urls <<'EDSCEOF'
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180314.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180313.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180312.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180311.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180310.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180309.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180308.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180307.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180306.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180305.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180304.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180303.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180302.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180301.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180228.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180227.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180226.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180225.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180224.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180223.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180222.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180221.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180220.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180219.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180218.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180217.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180216.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180215.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180214.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180213.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180212.L3b.DAY.SST.nc
https://oceandata.sci.gsfc.nasa.gov/cmr/getfile/TERRA_MODIS.20180211.L3b.DAY.SST.nc
EDSCEOF
