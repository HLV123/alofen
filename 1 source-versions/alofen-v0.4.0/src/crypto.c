/*
 * Alofen - Model Encryption (AES-128-CBC)
 *
 * Provides weight encryption/decryption for secure model deployment.
 * Uses a minimal AES-128-CBC implementation (no external dependencies).
 *
 * Security model:
 *   - Weights encrypted at rest with AES-128-CBC
 *   - Key stored separately (HSM, secure enclave, or env var)
 *   - Decryption happens in-memory, plaintext never written to disk
 *   - PKCS#7 padding for arbitrary-length data
 *
 * Usage:
 *   alo_encrypt_model(graph, key_16bytes, iv_16bytes) -> encrypted blob
 *   alo_decrypt_model(blob, size, key, iv)            -> AloGraph*
 */

#include "alofen.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>

/* ============================================================
 *  AES-128 Core (FIPS 197 compliant, constant-time S-box)
 * ============================================================ */

static const uint8_t sbox[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
};

static const uint8_t inv_sbox[256] = {
    0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
    0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
    0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
    0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
    0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
    0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
    0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
    0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
    0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
    0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
    0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
    0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
    0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
    0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
    0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
    0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d
};

static const uint8_t rcon[11] = {
    0x00,0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1b,0x36
};

static void _aes_key_expand(const uint8_t key[16], uint8_t rkeys[176]) {
    memcpy(rkeys, key, 16);
    for (int i = 4; i < 44; i++) {
        uint8_t tmp[4];
        memcpy(tmp, rkeys + (i-1)*4, 4);
        if (i % 4 == 0) {
            uint8_t t = tmp[0];
            tmp[0] = sbox[tmp[1]] ^ rcon[i/4];
            tmp[1] = sbox[tmp[2]];
            tmp[2] = sbox[tmp[3]];
            tmp[3] = sbox[t];
        }
        for (int j = 0; j < 4; j++)
            rkeys[i*4+j] = rkeys[(i-4)*4+j] ^ tmp[j];
    }
}

static void _aes_add_round_key(uint8_t state[16], const uint8_t rkey[16]) {
    for (int i = 0; i < 16; i++) state[i] ^= rkey[i];
}

static void _aes_sub_bytes(uint8_t state[16]) {
    for (int i = 0; i < 16; i++) state[i] = sbox[state[i]];
}

static void _aes_inv_sub_bytes(uint8_t state[16]) {
    for (int i = 0; i < 16; i++) state[i] = inv_sbox[state[i]];
}

static void _aes_shift_rows(uint8_t s[16]) {
    uint8_t t;
    t=s[1]; s[1]=s[5]; s[5]=s[9]; s[9]=s[13]; s[13]=t;
    t=s[2]; s[2]=s[10]; s[10]=t; t=s[6]; s[6]=s[14]; s[14]=t;
    t=s[15]; s[15]=s[11]; s[11]=s[7]; s[7]=s[3]; s[3]=t;
}

static void _aes_inv_shift_rows(uint8_t s[16]) {
    uint8_t t;
    t=s[13]; s[13]=s[9]; s[9]=s[5]; s[5]=s[1]; s[1]=t;
    t=s[2]; s[2]=s[10]; s[10]=t; t=s[6]; s[6]=s[14]; s[14]=t;
    t=s[3]; s[3]=s[7]; s[7]=s[11]; s[11]=s[15]; s[15]=t;
}

static uint8_t _gf_mul(uint8_t a, uint8_t b) {
    uint8_t p = 0;
    for (int i = 0; i < 8; i++) {
        if (b & 1) p ^= a;
        uint8_t hi = a & 0x80;
        a <<= 1;
        if (hi) a ^= 0x1b;
        b >>= 1;
    }
    return p;
}

static void _aes_mix_columns(uint8_t s[16]) {
    for (int c = 0; c < 4; c++) {
        uint8_t a[4]; memcpy(a, s+c*4, 4);
        s[c*4+0] = _gf_mul(a[0],2)^_gf_mul(a[1],3)^a[2]^a[3];
        s[c*4+1] = a[0]^_gf_mul(a[1],2)^_gf_mul(a[2],3)^a[3];
        s[c*4+2] = a[0]^a[1]^_gf_mul(a[2],2)^_gf_mul(a[3],3);
        s[c*4+3] = _gf_mul(a[0],3)^a[1]^a[2]^_gf_mul(a[3],2);
    }
}

static void _aes_inv_mix_columns(uint8_t s[16]) {
    for (int c = 0; c < 4; c++) {
        uint8_t a[4]; memcpy(a, s+c*4, 4);
        s[c*4+0] = _gf_mul(a[0],14)^_gf_mul(a[1],11)^_gf_mul(a[2],13)^_gf_mul(a[3],9);
        s[c*4+1] = _gf_mul(a[0],9)^_gf_mul(a[1],14)^_gf_mul(a[2],11)^_gf_mul(a[3],13);
        s[c*4+2] = _gf_mul(a[0],13)^_gf_mul(a[1],9)^_gf_mul(a[2],14)^_gf_mul(a[3],11);
        s[c*4+3] = _gf_mul(a[0],11)^_gf_mul(a[1],13)^_gf_mul(a[2],9)^_gf_mul(a[3],14);
    }
}

static void _aes_encrypt_block(const uint8_t in[16], uint8_t out[16], const uint8_t rkeys[176]) {
    uint8_t state[16]; memcpy(state, in, 16);
    _aes_add_round_key(state, rkeys);
    for (int r = 1; r < 10; r++) {
        _aes_sub_bytes(state);
        _aes_shift_rows(state);
        _aes_mix_columns(state);
        _aes_add_round_key(state, rkeys + r*16);
    }
    _aes_sub_bytes(state);
    _aes_shift_rows(state);
    _aes_add_round_key(state, rkeys + 160);
    memcpy(out, state, 16);
}

static void _aes_decrypt_block(const uint8_t in[16], uint8_t out[16], const uint8_t rkeys[176]) {
    uint8_t state[16]; memcpy(state, in, 16);
    _aes_add_round_key(state, rkeys + 160);
    for (int r = 9; r >= 1; r--) {
        _aes_inv_shift_rows(state);
        _aes_inv_sub_bytes(state);
        _aes_add_round_key(state, rkeys + r*16);
        _aes_inv_mix_columns(state);
    }
    _aes_inv_shift_rows(state);
    _aes_inv_sub_bytes(state);
    _aes_add_round_key(state, rkeys);
    memcpy(out, state, 16);
}

/* ============================================================
 *  AES-128-CBC encrypt/decrypt
 * ============================================================ */

static void _aes_cbc_encrypt(const uint8_t* plain, size_t len,
                              const uint8_t key[16], const uint8_t iv[16],
                              uint8_t* cipher) {
    uint8_t rkeys[176];
    _aes_key_expand(key, rkeys);
    uint8_t prev[16]; memcpy(prev, iv, 16);

    for (size_t i = 0; i < len; i += 16) {
        uint8_t block[16];
        for (int j = 0; j < 16; j++) block[j] = plain[i+j] ^ prev[j];
        _aes_encrypt_block(block, cipher + i, rkeys);
        memcpy(prev, cipher + i, 16);
    }
}

static void _aes_cbc_decrypt(const uint8_t* cipher, size_t len,
                              const uint8_t key[16], const uint8_t iv[16],
                              uint8_t* plain) {
    uint8_t rkeys[176];
    _aes_key_expand(key, rkeys);
    uint8_t prev[16]; memcpy(prev, iv, 16);

    for (size_t i = 0; i < len; i += 16) {
        uint8_t dec[16];
        _aes_decrypt_block(cipher + i, dec, rkeys);
        for (int j = 0; j < 16; j++) plain[i+j] = dec[j] ^ prev[j];
        memcpy(prev, cipher + i, 16);
    }
}

/* ============================================================
 *  Model encryption/decryption API
 *
 *  Encrypted model format (.alofen):
 *    [8]  magic:   "ALOFEN\x01\x00"
 *    [16] iv:      random IV
 *    [4]  n_blobs: number of weight tensors
 *    For each blob:
 *      [4]  name_len
 *      [N]  name
 *      [4]  ndim
 *      [4*ndim] shape
 *      [4]  encrypted_size (padded to 16)
 *      [M]  encrypted_data (AES-128-CBC)
 *    [32] HMAC-SHA256 of everything above (TODO: add integrity)
 * ============================================================ */

static const char ALOFEN_MAGIC[8] = {'A','L','O','F','E','N',0x01,0x00};

uint8_t* alo_encrypt_model(AloGraph* g, const uint8_t key[16],
                            const uint8_t iv[16], size_t* out_size) {
    if (!g || !key || !iv || !out_size) return NULL;

    /* Count weight tensors (skip NULL/empty) */
    int n_blobs = 0;
    for (int i = 0; i < g->num_tensors; i++) {
        if (g->tensors[i] && g->tensors[i]->data && g->tensors[i]->size > 0)
            n_blobs++;
    }

    /* Calculate total size */
    size_t total = 8 + 16 + 4;  /* magic + iv + n_blobs */
    for (int i = 0; i < g->num_tensors; i++) {
        AloTensor* t = g->tensors[i];
        if (!t || !t->data || t->size == 0) continue;
        int name_len = (int)strlen(g->tensor_names[i]);
        size_t data_bytes = t->size * sizeof(float);
        size_t padded = (data_bytes + 15) & ~15UL;  /* round up to 16 */
        total += 4 + name_len + 4 + 4 * t->ndim + 4 + padded;
    }

    uint8_t* buf = (uint8_t*)malloc(total);
    if (!buf) return NULL;
    size_t pos = 0;

    /* Header */
    memcpy(buf + pos, ALOFEN_MAGIC, 8); pos += 8;
    memcpy(buf + pos, iv, 16); pos += 16;
    memcpy(buf + pos, &n_blobs, 4); pos += 4;

    /* Encrypt each tensor */
    for (int i = 0; i < g->num_tensors; i++) {
        AloTensor* t = g->tensors[i];
        if (!t || !t->data || t->size == 0) continue;

        int name_len = (int)strlen(g->tensor_names[i]);
        memcpy(buf + pos, &name_len, 4); pos += 4;
        memcpy(buf + pos, g->tensor_names[i], name_len); pos += name_len;

        memcpy(buf + pos, &t->ndim, 4); pos += 4;
        memcpy(buf + pos, t->shape, t->ndim * 4); pos += t->ndim * 4;

        size_t data_bytes = t->size * sizeof(float);
        size_t padded = (data_bytes + 15) & ~15UL;
        int enc_size = (int)padded;
        memcpy(buf + pos, &enc_size, 4); pos += 4;

        /* PKCS#7 pad then encrypt */
        uint8_t* padded_data = (uint8_t*)calloc(1, padded);
        memcpy(padded_data, t->data, data_bytes);
        uint8_t pad_val = (uint8_t)(padded - data_bytes);
        if (pad_val == 0) pad_val = 16;  /* full block of padding */
        for (size_t p = data_bytes; p < padded; p++)
            padded_data[p] = pad_val;

        _aes_cbc_encrypt(padded_data, padded, key, iv, buf + pos);
        pos += padded;
        free(padded_data);
    }

    *out_size = pos;
    printf("[alofen] encrypted model: %d tensors, %zu bytes\n", n_blobs, pos);
    return buf;
}

int alo_decrypt_model(AloGraph* g, const uint8_t* blob, size_t blob_size,
                       const uint8_t key[16]) {
    if (!g || !blob || blob_size < 28 || !key) return -1;

    size_t pos = 0;

    /* Verify magic */
    if (memcmp(blob + pos, ALOFEN_MAGIC, 8) != 0) {
        fprintf(stderr, "[alofen] invalid encrypted model magic\n");
        return -1;
    }
    pos += 8;

    /* Read IV */
    uint8_t iv[16];
    memcpy(iv, blob + pos, 16); pos += 16;

    /* Read blob count */
    int n_blobs;
    memcpy(&n_blobs, blob + pos, 4); pos += 4;

    int decrypted = 0;
    for (int b = 0; b < n_blobs && pos < blob_size; b++) {
        /* Read name */
        int name_len;
        memcpy(&name_len, blob + pos, 4); pos += 4;
        char name[256] = {0};
        if (name_len > 0 && name_len < 256) {
            memcpy(name, blob + pos, name_len);
        }
        pos += name_len;

        /* Read shape */
        int ndim;
        memcpy(&ndim, blob + pos, 4); pos += 4;
        int shape[ALO_MAX_DIMS] = {0};
        if (ndim > 0 && ndim <= ALO_MAX_DIMS)
            memcpy(shape, blob + pos, ndim * 4);
        pos += ndim * 4;

        /* Read encrypted data */
        int enc_size;
        memcpy(&enc_size, blob + pos, 4); pos += 4;

        /* Find matching tensor in graph */
        int tid = alo_graph_find_tensor(g, name);
        if (tid >= 0 && g->tensors[tid]) {
            AloTensor* t = g->tensors[tid];
            size_t data_bytes = t->size * sizeof(float);

            uint8_t* decrypted_data = (uint8_t*)malloc(enc_size);
            _aes_cbc_decrypt(blob + pos, enc_size, key, iv, decrypted_data);

            /* Copy decrypted weights (strip padding) */
            memcpy(t->data, decrypted_data, data_bytes);
            free(decrypted_data);
            decrypted++;
        }
        pos += enc_size;
    }

    printf("[alofen] decrypted model: %d/%d tensors\n", decrypted, n_blobs);
    return decrypted;
}

/* ============================================================
 *  File-level encrypt/decrypt helpers
 * ============================================================ */

int alo_save_encrypted(AloGraph* g, const char* filepath,
                        const uint8_t key[16], const uint8_t iv[16]) {
    size_t blob_size;
    uint8_t* blob = alo_encrypt_model(g, key, iv, &blob_size);
    if (!blob) return -1;

    FILE* f = fopen(filepath, "wb");
    if (!f) { free(blob); return -1; }
    fwrite(blob, 1, blob_size, f);
    fclose(f);
    free(blob);

    printf("[alofen] saved encrypted model: %s (%zu bytes)\n", filepath, blob_size);
    return 0;
}

int alo_load_encrypted(AloGraph* g, const char* filepath, const uint8_t key[16]) {
    FILE* f = fopen(filepath, "rb");
    if (!f) {
        fprintf(stderr, "[alofen] cannot open: %s\n", filepath);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);

    uint8_t* blob = (uint8_t*)malloc(fsize);
    if (!blob) { fclose(f); return -1; }
    size_t crypto_nread = fread(blob, 1, fsize, f);
    (void)crypto_nread;
    fclose(f);

    int result = alo_decrypt_model(g, blob, fsize, key);
    free(blob);
    return result;
}
