/*
 * Crypto backend of git-crypt without the OpenSSL library.
 *
 * Replaces src/crypto-openssl-11.cpp. AES and SHA-1 are OpenSSL's own C
 * sources, extracted into openssl/. HMAC-SHA1 is built here on top of SHA-1
 * (RFC 2104), random bytes come from the operating system.
 *
 * Part of the git-crypt build in tools/git-crypt, licensed like git-crypt
 * under the GNU General Public License version 3 or later (src/COPYING).
 */

#include "crypto.hpp"
#include "key.hpp"
#include "util.hpp"

#include <openssl/aes.h>
#include <openssl/sha.h>

#include <cstring>
#include <sstream>

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace
{
    constexpr std::size_t SHA1_BLOCK_LEN  = SHA_CBLOCK;          // 64 bytes
    constexpr std::size_t SHA1_DIGEST_LEN = SHA_DIGEST_LENGTH;   // 20 bytes
    constexpr unsigned char HMAC_IPAD     = 0x36U;
    constexpr unsigned char HMAC_OPAD     = 0x5CU;
}

/*****************************************************************************/
/**
  * @brief Nothing to load, no error string tables
 **
******************************************************************************/
void init_crypto ()
{
}

struct Aes_ecb_encryptor::Aes_impl
{
    AES_KEY key;
};

/*****************************************************************************/
/**
  * @brief AES-256 key schedule
 **
******************************************************************************/
Aes_ecb_encryptor::Aes_ecb_encryptor (const unsigned char* raw_key) :
    impl(new Aes_impl)
{
    if (AES_set_encrypt_key(raw_key, KEY_LEN * 8, &(impl->key)) != 0)
    {
        throw Crypto_error("Aes_ecb_encryptor::Aes_ecb_encryptor", "AES_set_encrypt_key failed");
    }
}

/*****************************************************************************/
/**
  * @brief Wipes the key schedule
 **
******************************************************************************/
Aes_ecb_encryptor::~Aes_ecb_encryptor ()
{
    explicit_memset(&impl->key, '\0', sizeof(impl->key));
}

/*****************************************************************************/
/**
  * @brief One 16 byte block
 **
******************************************************************************/
void Aes_ecb_encryptor::encrypt (const unsigned char* plain, unsigned char* cipher)
{
    AES_encrypt(plain, cipher, &(impl->key));
}

struct Hmac_sha1_state::Hmac_impl
{
    SHA_CTX inner;   ///< SHA-1 of (key ^ ipad) || message
    SHA_CTX outer;   ///< SHA-1 of (key ^ opad) || inner digest
};

/*****************************************************************************/
/**
  * @brief HMAC (RFC 2104): a key longer than the block is hashed first, a
  *        shorter one is padded with zeros
 **
******************************************************************************/
Hmac_sha1_state::Hmac_sha1_state (const unsigned char* key, size_t key_len) :
    impl(new Hmac_impl)
{
    unsigned char keyBlock[SHA1_BLOCK_LEN];
    unsigned char padBlock[SHA1_BLOCK_LEN];

    std::memset(keyBlock, 0, sizeof(keyBlock));

    if (key_len > SHA1_BLOCK_LEN)
    {
        SHA_CTX keyHash;
        SHA1_Init(&keyHash);
        SHA1_Update(&keyHash, key, key_len);
        SHA1_Final(keyBlock, &keyHash);
        explicit_memset(&keyHash, 0, sizeof(keyHash));
    }
    else if (key_len > 0U)
    {
        std::memcpy(keyBlock, key, key_len);
    }

    for (std::size_t i = 0U; i < SHA1_BLOCK_LEN; i++)
    {
        padBlock[i] = keyBlock[i] ^ HMAC_IPAD;
    }
    SHA1_Init(&impl->inner);
    SHA1_Update(&impl->inner, padBlock, SHA1_BLOCK_LEN);

    for (std::size_t i = 0U; i < SHA1_BLOCK_LEN; i++)
    {
        padBlock[i] = keyBlock[i] ^ HMAC_OPAD;
    }
    SHA1_Init(&impl->outer);
    SHA1_Update(&impl->outer, padBlock, SHA1_BLOCK_LEN);

    explicit_memset(keyBlock, 0, sizeof(keyBlock));
    explicit_memset(padBlock, 0, sizeof(padBlock));
}

/*****************************************************************************/
/**
  * @brief Wipes both hash states, they depend on the key
 **
******************************************************************************/
Hmac_sha1_state::~Hmac_sha1_state ()
{
    explicit_memset(impl.get(), 0, sizeof(Hmac_impl));
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void Hmac_sha1_state::add (const unsigned char* buffer, size_t buffer_len)
{
    SHA1_Update(&impl->inner, buffer, buffer_len);
}

/*****************************************************************************/
/**
  * @brief Final digest, LEN bytes. Called once, like HMAC_Final
 **
******************************************************************************/
void Hmac_sha1_state::get (unsigned char* digest)
{
    unsigned char innerDigest[SHA1_DIGEST_LEN];

    SHA1_Final(innerDigest, &impl->inner);
    SHA1_Update(&impl->outer, innerDigest, SHA1_DIGEST_LEN);
    SHA1_Final(digest, &impl->outer);

    explicit_memset(innerDigest, 0, sizeof(innerDigest));
}

/*****************************************************************************/
/**
  * @brief Operating system CSPRNG: BCryptGenRandom on Windows, /dev/urandom
  *        elsewhere. Used for new keys only, file encryption is deterministic
 **
******************************************************************************/
void random_bytes (unsigned char* buffer, size_t len)
{
#ifdef _WIN32
    while (len > 0U)
    {
        const ULONG    chunk  = (len > 0x10000000U) ? 0x10000000UL : (ULONG)len;
        const NTSTATUS status = BCryptGenRandom(nullptr, buffer, chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG);

        if (status < 0)
        {
            std::ostringstream message;
            message << "BCryptGenRandom failed, status 0x" << std::hex << (unsigned long)status;
            throw Crypto_error("random_bytes", message.str());
        }

        buffer += chunk;
        len    -= chunk;
    }
#else
    const int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);

    if (fd < 0)
    {
        throw Crypto_error("random_bytes", "cannot open /dev/urandom");
    }

    while (len > 0U)
    {
        const ssize_t got = read(fd, buffer, len);

        if (got < 0)
        {
            if (errno == EINTR)
            {
                continue;
            }
            close(fd);
            throw Crypto_error("random_bytes", "cannot read /dev/urandom");
        }
        if (got == 0)
        {
            close(fd);
            throw Crypto_error("random_bytes", "/dev/urandom ended");
        }

        buffer += got;
        len    -= (size_t)got;
    }

    close(fd);
#endif
}
