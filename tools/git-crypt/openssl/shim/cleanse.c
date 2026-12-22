/*
 * OPENSSL_cleanse replacement for the extracted AES and SHA-1 sources
 */
#include <string.h>
#include <openssl/crypto.h>

/* Called through a volatile pointer, the optimizer cannot prove the wipe is dead */
static void *(*const volatile m_memsetFunc)(void *, int, size_t) = memset;

/*****************************************************************************/
/**
  * @brief Wipes memory that held secrets
 **
******************************************************************************/
void OPENSSL_cleanse(void *ptr, size_t len)
{
    m_memsetFunc(ptr, 0, len);
}
