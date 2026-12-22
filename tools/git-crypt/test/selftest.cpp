/*
 * Known answer tests of the crypto backend (crypto-builtin.cpp):
 * AES-256 FIPS-197, SHA-1 FIPS 180 examples, HMAC-SHA1 RFC 2202, random bytes.
 *
 * Part of the git-crypt build in tools/git-crypt, licensed like git-crypt
 * under the GNU General Public License version 3 or later (src/COPYING).
 */

#include "crypto.hpp"

#include <openssl/sha.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

const char* argv0 = "git-crypt-selftest";

namespace
{
    int m_checks   = 0;
    int m_failures = 0;

    /*****************************************************************************/
    /**
      * @brief
     **
    ******************************************************************************/
    std::string ToHex(const unsigned char* data, const std::size_t len)
    {
        static const char DIGITS[] = "0123456789abcdef";
        std::string       text;

        for (std::size_t i = 0U; i < len; i++)
        {
            text += DIGITS[data[i] >> 4U];
            text += DIGITS[data[i] & 0x0FU];
        }
        return text;
    }

    /*****************************************************************************/
    /**
      * @brief
     **
    ******************************************************************************/
    std::vector<unsigned char> FromHex(const char* hex)
    {
        std::vector<unsigned char> data;

        for (std::size_t i = 0U; (hex[i] != '\0') && (hex[i + 1U] != '\0'); i += 2U)
        {
            const char pair[3] = { hex[i], hex[i + 1U], '\0' };
            data.push_back((unsigned char)std::strtoul(pair, nullptr, 16));
        }
        return data;
    }

    /*****************************************************************************/
    /**
      * @brief
     **
    ******************************************************************************/
    void Expect(const char* name, const std::string& got, const char* expected)
    {
        m_checks++;
        if (got != expected)
        {
            m_failures++;
            std::printf("FAIL %s\n     got      %s\n     expected %s\n", name, got.c_str(), expected);
        }
        else
        {
            std::printf("ok   %s\n", name);
        }
    }

    /*****************************************************************************/
    /**
      * @brief FIPS-197 appendix C.3
     **
    ******************************************************************************/
    void TestAes()
    {
        const std::vector<unsigned char> key   = FromHex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
        const std::vector<unsigned char> plain = FromHex("00112233445566778899aabbccddeeff");
        unsigned char                    cipher[16];

        Aes_ecb_encryptor aes(key.data());
        aes.encrypt(plain.data(), cipher);
        Expect("AES-256 FIPS-197 C.3", ToHex(cipher, sizeof(cipher)), "8ea2b7ca516745bfeafc49904b496089");
    }

    /*****************************************************************************/
    /**
      * @brief
     **
    ******************************************************************************/
    std::string Sha1(const std::string& data, const std::size_t repeat = 1U)
    {
        SHA_CTX       ctx;
        unsigned char digest[SHA_DIGEST_LENGTH];

        SHA1_Init(&ctx);
        for (std::size_t r = 0U; r < repeat; r++)
        {
            SHA1_Update(&ctx, data.data(), data.size());
        }
        SHA1_Final(digest, &ctx);
        return ToHex(digest, sizeof(digest));
    }

    /*****************************************************************************/
    /**
      * @brief FIPS 180 examples
     **
    ******************************************************************************/
    void TestSha1()
    {
        Expect("SHA-1 \"abc\"", Sha1("abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
        Expect("SHA-1 448 bit message", Sha1("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
               "84983e441c3bd26ebaae4aa1f95129e5e54670f1");
        Expect("SHA-1 million 'a'", Sha1(std::string(1000U, 'a'), 1000U), "34aa973cd4c4daa4f61eeb2bdbad27316534016f");
    }

    /*****************************************************************************/
    /**
      * @brief
     **
    ******************************************************************************/
    std::string Hmac(const std::vector<unsigned char>& key, const std::string& data)
    {
        Hmac_sha1_state hmac(key.data(), key.size());
        unsigned char   digest[Hmac_sha1_state::LEN];

        hmac.add((const unsigned char*)data.data(), data.size());
        hmac.get(digest);
        return ToHex(digest, sizeof(digest));
    }

    /*****************************************************************************/
    /**
      * @brief RFC 2202 test cases, short key, key longer than the block
     **
    ******************************************************************************/
    void TestHmac()
    {
        Expect("HMAC-SHA1 RFC 2202 #1", Hmac(std::vector<unsigned char>(20U, 0x0BU), "Hi There"),
               "b617318655057264e28bc0b6fb378c8ef146be00");
        Expect("HMAC-SHA1 RFC 2202 #2", Hmac(std::vector<unsigned char>{ 'J', 'e', 'f', 'e' }, "what do ya want for nothing?"),
               "effcdf6ae5eb2fa2d27416d5f184df9c259a7c79");
        Expect("HMAC-SHA1 RFC 2202 #3", Hmac(std::vector<unsigned char>(20U, 0xAAU), std::string(50U, (char)0xDD)),
               "125d7342b9ac11cd91a39af48aa17b4f63f175d3");
        Expect("HMAC-SHA1 RFC 2202 #6", Hmac(std::vector<unsigned char>(80U, 0xAAU), "Test Using Larger Than Block-Size Key - Hash Key First"),
               "aa4ae5e15272d00e95705637ce8a3b55ed402112");
        Expect("HMAC-SHA1 RFC 2202 #7", Hmac(std::vector<unsigned char>(80U, 0xAAU),
                                             "Test Using Larger Than Block-Size Key and Larger Than One Block-Size Data"),
               "e8e99d0f45237d786d6bbaa7965c7808bbff1a91");
    }

    /*****************************************************************************/
    /**
      * @brief git-crypt CTR mode: counter block = nonce || 32 bit big endian
      *        block number. Encrypting twice gives the plain text back
     **
    ******************************************************************************/
    void TestCtr()
    {
        const std::vector<unsigned char> key   = FromHex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f");
        const std::vector<unsigned char> nonce = FromHex("f0f1f2f3f4f5f6f7f8f9fafb");
        std::vector<unsigned char>       plain(100U);
        std::vector<unsigned char>       cipher(plain.size());
        std::vector<unsigned char>       back(plain.size());

        for (std::size_t i = 0U; i < plain.size(); i++)
        {
            plain[i] = (unsigned char)i;
        }

        {
            Aes_ctr_encryptor ctr(key.data(), nonce.data());
            ctr.process(plain.data(), cipher.data(), plain.size());
        }
        {
            Aes_ctr_decryptor ctr(key.data(), nonce.data());
            ctr.process(cipher.data(), back.data(), cipher.size());
        }

        // First block by hand: AES(nonce || 00000000) xor plain
        unsigned char counter[16];
        unsigned char pad[16];
        std::memcpy(counter, nonce.data(), 12U);
        std::memset(counter + 12, 0, 4U);
        Aes_ecb_encryptor aes(key.data());
        aes.encrypt(counter, pad);

        bool firstBlock = true;
        for (std::size_t i = 0U; i < 16U; i++)
        {
            firstBlock = firstBlock && (cipher[i] == (unsigned char)(plain[i] ^ pad[i]));
        }

        Expect("AES-CTR first block", firstBlock ? "match" : "differ", "match");
        Expect("AES-CTR round trip", (back == plain) ? "match" : "differ", "match");
    }

    /*****************************************************************************/
    /**
      * @brief Not a randomness test, only that the call works and fills
     **
    ******************************************************************************/
    void TestRandom()
    {
        unsigned char first[64];
        unsigned char second[64];

        std::memset(first, 0, sizeof(first));
        std::memset(second, 0, sizeof(second));
        random_bytes(first, sizeof(first));
        random_bytes(second, sizeof(second));

        Expect("random bytes differ", (std::memcmp(first, second, sizeof(first)) != 0) ? "yes" : "no", "yes");
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
int main()
{
    init_crypto();

    try
    {
        TestAes();
        TestSha1();
        TestHmac();
        TestCtr();
        TestRandom();
    }
    catch (const Crypto_error& error)
    {
        std::printf("FAIL crypto error in %s: %s\n", error.where.c_str(), error.message.c_str());
        m_failures++;
    }

    std::printf("%d checks, %d failures\n", m_checks, m_failures);
    return (m_failures == 0) ? 0 : 1;
}
