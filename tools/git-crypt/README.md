# git-crypt for OpenFlatland

Transparent encryption of `libraries/snn-core/` (rule in the repository's
`.gitattributes`). This folder holds everything needed to build git-crypt
with the project's own compiler: no OpenSSL library and no precompiled
binaries.

This folder must **not** be encrypted itself, a fresh clone builds git-crypt
from it and then unlocks the core.

## Contents

| Folder / file | What it is |
|---|---|
| `src/` | git-crypt sources, unchanged, except `crypto-openssl-11.cpp` (not used) |
| `crypto-builtin.cpp` | Crypto backend that replaces `crypto-openssl-11.cpp` |
| `openssl/` | The parts of OpenSSL git-crypt needs: AES and SHA-1 |
| `openssl/shim/` | Replacements for the OpenSSL configuration headers those parts include |
| `test/selftest.cpp` | Known answer tests: AES-256 (FIPS-197), SHA-1 (FIPS 180), HMAC-SHA1 (RFC 2202) |
| `test/compat_test.sh` | End to end check against the `openssl` command line tool |
| `build.bat`, `CMakeLists.txt` | Build |

### Sources

| Project | Commit | Version |
|---|---|---|
| git-crypt (https://github.com/AGWA/git-crypt) | `8c7a90ff38fc9daf41e5f6ccb3f105ee82782231` | 0.8.0 + 9 commits |
| OpenSSL (https://github.com/openssl/openssl) | `9f08dad1be856454f2f0efa69ea1defeea26d00f` | master, 4.0 development |

OpenSSL files copied unchanged:

```
crypto/aes/aes_core.c            AES, the constant time variant (OPENSSL_AES_CONST_TIME)
crypto/aes/aes_local.h
crypto/sha/sha_local.h           SHA-1
include/crypto/md32_common.inc   hash block template used by SHA-1
include/internal/endian.h
include/openssl/aes.h
include/openssl/sha.h
LICENSE.txt
```

## What git-crypt uses from OpenSSL and where it comes from now

| git-crypt needs | Before (OpenSSL library) | Now |
|---|---|---|
| AES-256 block encryption | `AES_set_encrypt_key`, `AES_encrypt` | same OpenSSL code, `openssl/crypto/aes/aes_core.c` |
| HMAC-SHA1 | `HMAC_*` (EVP and provider machinery) | RFC 2104 in `crypto-builtin.cpp` on OpenSSL's SHA-1 |
| Random bytes for new keys | `RAND_bytes` (OpenSSL DRBG) | operating system: `BCryptGenRandom` on Windows, `/dev/urandom` elsewhere |

File encryption itself (AES-256-CTR, nonce from HMAC-SHA1) is git-crypt's
own code in `src/crypto.cpp` and `src/commands.cpp`, unchanged. Encrypted
files and key files are the same format as the original git-crypt.

## Build

Needs GCC MinGW (`C:\mingw64`) and CMake, both already used by OpenFlatland.

```
tools\git-crypt\build.bat                    installs into tools\git-crypt\bin
tools\git-crypt\build.bat C:\tools\git-crypt installs into another folder
```

The script also runs the self-test. Put the install folder on the PATH.

**git-crypt writes the full path of `git-crypt.exe` into `.git\config`**
(filters `git-crypt.clean`, `git-crypt.smudge`, `diff.git-crypt.textconv`).
Keep the program where it was when `git-crypt init` or `unlock` ran, or
update those three entries. `git clean -x` deletes `bin/`, rebuild with
`build.bat` afterwards.

## Tests

```
build\git-crypt-selftest.exe
sh test/compat_test.sh build/git-crypt.exe <empty scratch folder>
```

`compat_test.sh` (Git Bash) encrypts a file with this git-crypt, rebuilds the
stored blob with `openssl` (HMAC-SHA1 nonce, AES-256-CTR) and checks it byte
for byte, then unlocks a clone with the exported key.

## Licenses

- git-crypt: GNU GPL version 3 or later, `src/COPYING`. `crypto-builtin.cpp`
  and the tests are part of this build and under the same license.
- OpenSSL: Apache License 2.0, `openssl/LICENSE.txt`.

git-crypt is a separate program used on the repository, it does not change
the license of OpenFlatland.
