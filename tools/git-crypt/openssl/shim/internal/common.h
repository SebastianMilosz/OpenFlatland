/*
 * Replacement for the OpenSSL header of the same name. Only what the
 * extracted AES and SHA-1 sources need, see tools/git-crypt/README.md
 */
#ifndef GIT_CRYPT_SHIM_INTERNAL_COMMON_H
#define GIT_CRYPT_SHIM_INTERNAL_COMMON_H

/* Branch hints, same definition as OpenSSL include/internal/common.h */
#if defined(__GNUC__) || defined(__clang__)
#define ossl_likely(x) __builtin_expect(!!(x), 1)
#define ossl_unlikely(x) __builtin_expect(!!(x), 0)
#else
#define ossl_likely(x) (x)
#define ossl_unlikely(x) (x)
#endif

#endif
