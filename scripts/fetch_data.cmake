# Downloads the Tier 1 datasets into data/ and verifies their SHA-256 hashes.
#
# Usage, from the repository root:
#   cmake -P scripts/fetch_data.cmake
#
# Dataset: Optical Recognition of Handwritten Digits (optdigits). E. Alpaydin and C. Kaynak,
# UCI Machine Learning Repository, 1998. Licensed CC BY 4.0. optdigits.tra holds 3,823
# training images and optdigits.tes 1,797 test images written by different people.
get_filename_component(root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(dest "${root}/data/optdigits")
set(base_url "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits")
set(files
  "optdigits.tra|e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"
  "optdigits.tes|6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8")

file(MAKE_DIRECTORY "${dest}")
foreach(entry IN LISTS files)
  string(REPLACE "|" ";" parts "${entry}")
  list(GET parts 0 name)
  list(GET parts 1 hash)
  set(target "${dest}/${name}")
  if(EXISTS "${target}")
    file(SHA256 "${target}" actual)
    if(actual STREQUAL hash)
      message(STATUS "${name}: present, hash verified")
      continue()
    endif()
    message(STATUS "${name}: hash mismatch, downloading again")
  endif()
  message(STATUS "${name}: downloading")
  file(DOWNLOAD "${base_url}/${name}" "${target}"
    EXPECTED_HASH SHA256=${hash}
    STATUS status
    TLS_VERIFY ON)
  list(GET status 0 code)
  if(NOT code EQUAL 0)
    list(GET status 1 reason)
    message(FATAL_ERROR "Download of ${name} failed: ${reason}")
  endif()
endforeach()
message(STATUS "Data ready in ${dest}")
