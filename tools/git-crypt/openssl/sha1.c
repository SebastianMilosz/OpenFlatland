/*
 * SHA-1 from OpenSSL: the implementation is in crypto/sha/sha_local.h and
 * crypto/md32_common.inc, both copied unchanged. OpenSSL's sha1dgst.c adds
 * only an SSLv3 helper that git-crypt does not need
 */
#include <openssl/crypto.h>
#include <openssl/sha.h>

#include "crypto/sha/sha_local.h"
