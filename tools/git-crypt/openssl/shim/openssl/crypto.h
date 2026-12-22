/*
 * Replacement for the OpenSSL header of the same name. Only what the
 * extracted AES and SHA-1 sources need, see tools/git-crypt/README.md
 */
#ifndef GIT_CRYPT_SHIM_OPENSSL_CRYPTO_H
#define GIT_CRYPT_SHIM_OPENSSL_CRYPTO_H

#include <stddef.h>
#include <openssl/e_os2.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Wipes memory that held secrets, the compiler must not drop it */
void OPENSSL_cleanse(void *ptr, size_t len);

#ifdef __cplusplus
}
#endif

#endif
