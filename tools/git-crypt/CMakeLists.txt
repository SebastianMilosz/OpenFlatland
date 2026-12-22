cmake_minimum_required(VERSION 3.22)

# git-crypt without the OpenSSL library: AES and SHA-1 are OpenSSL's own
# sources extracted into openssl/, see README.md
project(git_crypt VERSION 0.8.0 LANGUAGES C CXX)

# Extracted OpenSSL parts: constant time AES and SHA-1
add_library(git_crypt_openssl STATIC
    openssl/crypto/aes/aes_core.c
    openssl/sha1.c
    openssl/shim/cleanse.c
)

target_include_directories(git_crypt_openssl
    PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/openssl/shim
            ${CMAKE_CURRENT_SOURCE_DIR}/openssl/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/openssl
)

target_compile_definitions(git_crypt_openssl PRIVATE OPENSSL_AES_CONST_TIME)
set_target_properties(git_crypt_openssl PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES)
target_compile_options(git_crypt_openssl PRIVATE -O2 -Wall -Wextra)

# git-crypt sources, unchanged except the crypto backend.
# util.cpp and coprocess.cpp include their platform files themselves
add_library(git_crypt_core STATIC
    src/commands.cpp
    src/coprocess.cpp
    src/crypto.cpp
    src/fhstream.cpp
    src/gpg.cpp
    src/key.cpp
    src/parse_options.cpp
    src/util.cpp
    crypto-builtin.cpp
)

target_include_directories(git_crypt_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(git_crypt_core PUBLIC git_crypt_openssl)

if(WIN32)
    target_link_libraries(git_crypt_core PUBLIC bcrypt)
endif()

set_target_properties(git_crypt_core PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED YES)

# Upstream flags for the git-crypt sources
target_compile_options(git_crypt_core PRIVATE -O2 -Wall -pedantic -Wno-long-long)

add_executable(git-crypt src/git-crypt.cpp)
add_executable(git-crypt-selftest test/selftest.cpp)

foreach(program git-crypt git-crypt-selftest)
    target_link_libraries(${program} PRIVATE git_crypt_core)
    set_target_properties(${program} PROPERTIES CXX_STANDARD 11 CXX_STANDARD_REQUIRED YES)
    target_compile_options(${program} PRIVATE -O2 -Wall -pedantic -Wno-long-long)

    # One file, no compiler runtime DLLs next to it
    if(MINGW)
        target_link_options(${program} PRIVATE -static -static-libgcc -static-libstdc++)
    endif()
endforeach()

enable_testing()
add_test(NAME selftest COMMAND git-crypt-selftest)
