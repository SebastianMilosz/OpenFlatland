#!/bin/sh
# ---------------------------------------------------------------------------
# End to end check of this git-crypt build against the OpenSSL command line
# tool (an independent implementation, e.g. the one shipped with Git):
#   1. commits an encrypted file with git-crypt in a scratch repository
#   2. rebuilds the stored blob with openssl: nonce = HMAC-SHA1 of the plain
#      text, cipher text = AES-256-CTR (counter = nonce || 32 bit block number)
#   3. clones the repository and unlocks it with the exported key
# The stored blob must be byte identical to what the git-crypt file format
# (and so the original git-crypt) produces.
#
# Usage: compat_test.sh <git-crypt.exe> <empty scratch folder>
# ---------------------------------------------------------------------------
set -e

GIT_CRYPT=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
WORK=$2

fail()
{
    echo "FAIL $1"
    exit 1
}

hex()
{
    od -An -v -tx1 | tr -d ' \n'
}

mkdir -p "$WORK"
cd "$WORK"
rm -rf repo clone
mkdir repo
cd repo

git init -q
git config user.name  test
git config user.email test@localhost
"$GIT_CRYPT" init
echo 'secret.bin filter=git-crypt diff=git-crypt' > .gitattributes

# 1000 bytes: several AES blocks and a partial last one
head -c 1000 /dev/urandom > secret.bin
git add .gitattributes secret.bin
git commit -q -m test
"$GIT_CRYPT" export-key ../key.bin
git cat-file -p HEAD:secret.bin > ../blob.bin
cd ..

# Key file: magic, format 2, header end, entry version 0, AES key, HMAC key, end
[ "$(wc -c < key.bin)" -eq 148 ] || fail "key file size"
[ "$(head -c 40 key.bin | hex)" = "004749544352595054"'4b4559'"00000002000000000000000100000004000000000000000300000020" ] || fail "key file layout"
AES_KEY=$(tail -c +41 key.bin | head -c 32 | hex)
HMAC_KEY=$(tail -c +81 key.bin | head -c 64 | hex)

# Blob: "\0GITCRYPT\0", 12 byte nonce, cipher text
[ "$(head -c 10 blob.bin | hex)" = "00474954435259505400" ] || fail "blob header"
NONCE=$(tail -c +11 blob.bin | head -c 12 | hex)
tail -c +23 blob.bin > cipher.bin

HMAC=$(openssl dgst -sha1 -mac HMAC -macopt "hexkey:$HMAC_KEY" -r repo/secret.bin | cut -c1-24)
[ "$HMAC" = "$NONCE" ] || fail "nonce is not HMAC-SHA1 of the plain text ($NONCE / $HMAC)"
echo "ok   nonce = HMAC-SHA1(plain text) (openssl)"

openssl enc -aes-256-ctr -K "$AES_KEY" -iv "${NONCE}00000000" -in repo/secret.bin -out expected.bin
cmp -s expected.bin cipher.bin || fail "cipher text differs from openssl AES-256-CTR"
echo "ok   cipher text = AES-256-CTR(plain text) (openssl)"

# Unlock a fresh clone with the exported key
git clone -q repo clone
cd clone
"$GIT_CRYPT" unlock ../key.bin
cmp -s secret.bin ../repo/secret.bin || fail "unlocked clone differs"
echo "ok   clone unlocked with the exported key"

"$GIT_CRYPT" lock
cmp -s secret.bin ../blob.bin || fail "locked file is not the stored blob"
echo "ok   lock restores the encrypted file"

echo "all compatibility checks passed"
