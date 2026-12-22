/*
 * Replacement for the OpenSSL header of the same name. Only what the
 * extracted AES and SHA-1 sources need, see tools/git-crypt/README.md
 */
#ifndef GIT_CRYPT_SHIM_OPENSSL_MACROS_H
#define GIT_CRYPT_SHIM_OPENSSL_MACROS_H

/* The low level AES and SHA-1 functions are used directly, no deprecation marks */
#define OSSL_DEPRECATEDIN_3_0

#endif
