/* TU 3b: Full 0..0x10FFFF Unicode ByteLevel DFA (compiled at -O1 to keep hot TU compile sub-350ms). */

#include "native_bpe_internal.h"

static inline size_t scan_lower_run_u(const uint8_t* s, size_t pos, size_t len) {
    while (pos < len && (uint8_t)(s[pos] - 'a') < 26U) ++pos;
    return pos;
}

static inline size_t scan_alpha_run_u(const uint8_t* s, size_t pos, size_t len) {
    while (pos < len && (uint8_t)((s[pos] | 0x20U) - 'a') < 26U) ++pos;
    return pos;
}

static inline size_t match_contraction_ci_u(const uint8_t* s, size_t pos, size_t len) {
    if (pos + 1 >= len || s[pos] != '\'') return 0;
    uint8_t c1 = s[pos + 1] | 0x20U;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < len) {
        uint8_t c2 = s[pos + 2] | 0x20U;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

static inline int32_t decode_utf8_full_strict(const uint8_t* s, size_t len, size_t* pos_io) {
    size_t pos = *pos_io;
    if (pos >= len) return -1;
    uint8_t b0 = s[pos];
    if (b0 < 0x80U) {
        *pos_io = pos + 1;
        return (int32_t)b0;
    }
    if ((b0 & 0xE0U) == 0xC0U) {
        if (pos + 1 >= len || (s[pos + 1] & 0xC0U) != 0x80U) { *pos_io = pos + 1; return -1; }
        int32_t cp = ((int32_t)(b0 & 0x1FU) << 6) | (int32_t)(s[pos + 1] & 0x3FU);
        *pos_io = pos + 2;
        return (cp >= 0x80) ? cp : -1;
    }
    if ((b0 & 0xF0U) == 0xE0U) {
        if (pos + 2 >= len || (s[pos + 1] & 0xC0U) != 0x80U || (s[pos + 2] & 0xC0U) != 0x80U) {
            *pos_io = pos + 1; return -1;
        }
        int32_t cp = ((int32_t)(b0 & 0x0FU) << 12) | ((int32_t)(s[pos + 1] & 0x3FU) << 6) |
                     (int32_t)(s[pos + 2] & 0x3FU);
        *pos_io = pos + 3;
        return (cp >= 0x800 && (cp < 0xD800 || cp > 0xDFFF)) ? cp : -1;
    }
    if ((b0 & 0xF8U) == 0xF0U) {
        if (pos + 3 >= len || (s[pos + 1] & 0xC0U) != 0x80U ||
            (s[pos + 2] & 0xC0U) != 0x80U || (s[pos + 3] & 0xC0U) != 0x80U) {
            *pos_io = pos + 1; return -1;
        }
        int32_t cp = ((int32_t)(b0 & 0x07U) << 18) | ((int32_t)(s[pos + 1] & 0x3FU) << 12) |
                     ((int32_t)(s[pos + 2] & 0x3FU) << 6) | (int32_t)(s[pos + 3] & 0x3FU);
        *pos_io = pos + 4;
        return (cp >= 0x10000 && cp <= 0x10FFFF) ? cp : -1;
    }
    *pos_io = pos + 1;
    return -1;
}

static inline void peek_ucd_cp(
    const uint8_t* s, size_t pos, size_t len, int32_t* out_cp, size_t* out_np, uint8_t* out_cat
) {
    size_t p = pos;
    int32_t cp = decode_utf8_full_strict(s, len, &p);
    *out_cp = cp;
    *out_np = p;
    *out_cat = halo_ucd_lookup(cp) & HALO_UC_CAT_MASK;
}

static inline bool uc_is_letter(uint8_t c) { return c == HALO_UC_LL || c == HALO_UC_UU || c == HALO_UC_LM_LO; }
static inline bool uc_is_o200k_upper(uint8_t c) { return c == HALO_UC_UU || c == HALO_UC_LM_LO || c == HALO_UC_MARK; }
static inline bool uc_is_o200k_lower(uint8_t c) { return c == HALO_UC_LL || c == HALO_UC_LM_LO || c == HALO_UC_MARK; }
static inline bool uc_is_o200k_word(uint8_t c) {
    return c == HALO_UC_LL || c == HALO_UC_UU || c == HALO_UC_LM_LO || c == HALO_UC_MARK;
}
static inline bool uc_is_alnum(uint8_t c) { return uc_is_letter(c) || c == HALO_UC_NUM; }
static inline bool uc_is_punct(uint8_t c) { return c == HALO_UC_OTHER || c == HALO_UC_MARK; }

static size_t try_o200k_word_from(
    const uint8_t* s, size_t wstart, size_t len, bool has_contractions
) {
    if (wstart >= len) return 0;
    int32_t c; size_t np; uint8_t cat;
    peek_ucd_cp(s, wstart, len, &c, &np, &cat);
    if (!uc_is_o200k_word(cat)) return 0;
    size_t p = wstart;
    size_t last_both_end = 0;
    while (p < len) {
        peek_ucd_cp(s, p, len, &c, &np, &cat);
        if (!uc_is_o200k_upper(cat)) break;
        if (cat == HALO_UC_LM_LO || cat == HALO_UC_MARK) last_both_end = np;
        p = np;
    }
    if (p < len) {
        peek_ucd_cp(s, p, len, &c, &np, &cat);
        if (cat == HALO_UC_LL) {
            p = np;
            while (p < len) {
                peek_ucd_cp(s, p, len, &c, &np, &cat);
                if (!uc_is_o200k_lower(cat)) break;
                p = np;
            }
            if (has_contractions) p += match_contraction_ci_u(s, p, len);
            return p;
        }
    }
    if (last_both_end > 0) {
        size_t end_p = last_both_end;
        if (has_contractions) end_p += match_contraction_ci_u(s, end_p, len);
        return end_p;
    }
    if (p > wstart) {
        size_t end_p = p;
        if (has_contractions) end_p += match_contraction_ci_u(s, end_p, len);
        return end_p;
    }
    return 0;
}

static size_t scan_unicode_bl_piece(
    const uint8_t* s, size_t pos, size_t len, int mode
) {
    const bool is_o200k_fam = (mode == HALO_MODE_BYTELEVEL_O200K || mode == HALO_MODE_BYTELEVEL_TEKKEN);
    const bool has_contr = (mode == HALO_MODE_BYTELEVEL_O200K || mode == HALO_MODE_BYTELEVEL_QWEN2 ||
                            mode == HALO_MODE_BYTELEVEL_CL100K);
    const size_t max_digits = (mode == HALO_MODE_BYTELEVEL_O200K || mode == HALO_MODE_BYTELEVEL_CL100K) ? 3U : 1U;
    const bool punct_slash = is_o200k_fam;

    const uint8_t b0 = s[pos];
    if (HALO_LIKELY(b0 < 0x80U)) {
        const uint8_t* cc = g_halo_ascii_cc;
        const uint8_t c0 = cc[b0];
        if (is_o200k_fam) {
            if (HALO_LIKELY(b0 == ' ' && pos + 1 < len && (uint8_t)(s[pos + 1] - 'a') < 26U)) {
                size_t ep = scan_lower_run_u(s, pos + 2, len);
                if (ep == len || s[ep] < 0x80U) {
                    if (has_contr && ep < len && s[ep] == '\'') ep += match_contraction_ci_u(s, ep, len);
                    return ep;
                }
            } else if (c0 & HALO_CC_ALPHA) {
                size_t ep = pos + 1;
                if (c0 & HALO_CC_UPPER) {
                    while (ep < len && (cc[s[ep]] & HALO_CC_UPPER)) ++ep;
                    if (ep < len && (uint8_t)(s[ep] - 'a') < 26U) ep = scan_lower_run_u(s, ep + 1, len);
                } else {
                    ep = scan_lower_run_u(s, ep, len);
                }
                if (ep == len || s[ep] < 0x80U) {
                    if (has_contr && ep < len && s[ep] == '\'') ep += match_contraction_ci_u(s, ep, len);
                    return ep;
                }
            } else if (!(c0 & (HALO_CC_NL | HALO_CC_DIGIT)) && pos + 1 < len && (cc[s[pos + 1]] & HALO_CC_ALPHA)) {
                size_t ep = pos + 1;
                if (cc[s[ep]] & HALO_CC_UPPER) {
                    ++ep;
                    while (ep < len && (cc[s[ep]] & HALO_CC_UPPER)) ++ep;
                    if (ep < len && (uint8_t)(s[ep] - 'a') < 26U) ep = scan_lower_run_u(s, ep + 1, len);
                } else {
                    ep = scan_lower_run_u(s, ep + 1, len);
                }
                if (ep == len || s[ep] < 0x80U) {
                    if (has_contr && ep < len && s[ep] == '\'') ep += match_contraction_ci_u(s, ep, len);
                    return ep;
                }
            } else if (c0 & HALO_CC_DIGIT) {
                size_t ep = pos + 1;
                if (max_digits > 1 && ep < len && (cc[s[ep]] & HALO_CC_DIGIT)) {
                    ++ep;
                    if (ep < len && (cc[s[ep]] & HALO_CC_DIGIT)) ++ep;
                }
                if (ep == len || s[ep] < 0x80U || (ep - pos == max_digits)) return ep;
            } else if ((c0 & HALO_CC_PUNCT) && (pos + 1 == len || (s[pos + 1] < 0x80U && !(cc[s[pos + 1]] & HALO_CC_ALPHA)))) {
                size_t ep = pos + 1;
                while (ep < len && (cc[s[ep]] & HALO_CC_PUNCT)) ++ep;
                if (ep == len || s[ep] < 0x80U) {
                    while (ep < len && (s[ep] == '\r' || s[ep] == '\n' || s[ep] == '/')) ++ep;
                    return ep;
                }
            } else if ((c0 & HALO_CC_WS) && (pos + 1 == len || (s[pos + 1] < 0x80U && !(cc[s[pos + 1]] & (HALO_CC_ALPHA | HALO_CC_PUNCT))))) {
                size_t ws_end = pos + 1;
                size_t last_nl = (c0 & HALO_CC_NL) ? (pos + 1) : 0;
                while (ws_end < len && (cc[s[ws_end]] & HALO_CC_WS)) {
                    if (cc[s[ws_end]] & HALO_CC_NL) last_nl = ws_end + 1;
                    ++ws_end;
                }
                if (ws_end == len || s[ws_end] < 0x80U) {
                    if (last_nl > 0) return last_nl;
                    if (ws_end == len || ws_end - pos == 1) return ws_end;
                    return ws_end - 1;
                }
            }
        } else {
            if (b0 == ' ' && pos + 1 < len && (cc[s[pos + 1]] & HALO_CC_ALPHA)) {
                size_t ep = scan_alpha_run_u(s, pos + 2, len);
                if (ep == len || s[ep] < 0x80U) return ep;
            } else if (c0 & HALO_CC_ALPHA) {
                size_t ep = scan_alpha_run_u(s, pos + 1, len);
                if (ep == len || s[ep] < 0x80U) return ep;
            } else if (b0 == '\'' && match_contraction_ci_u(s, pos, len) > 0) {
                return pos + match_contraction_ci_u(s, pos, len);
            } else if (!(c0 & (HALO_CC_NL | HALO_CC_DIGIT)) && pos + 1 < len && (cc[s[pos + 1]] & HALO_CC_ALPHA)) {
                size_t ep = scan_alpha_run_u(s, pos + 2, len);
                if (ep == len || s[ep] < 0x80U) return ep;
            } else if (c0 & HALO_CC_DIGIT) {
                size_t ep = pos + 1;
                if (max_digits > 1 && ep < len && (cc[s[ep]] & HALO_CC_DIGIT)) {
                    ++ep;
                    if (ep < len && (cc[s[ep]] & HALO_CC_DIGIT)) ++ep;
                }
                if (ep == len || s[ep] < 0x80U || (ep - pos == max_digits)) return ep;
            }
        }
    }

    int32_t cp0; size_t np0; uint8_t cat0;
    peek_ucd_cp(s, pos, len, &cp0, &np0, &cat0);

    if (!is_o200k_fam && has_contr && cp0 == '\'') {
        size_t clen = match_contraction_ci_u(s, pos, len);
        if (clen) return pos + clen;
    }

    if (is_o200k_fam) {
        bool can_be_prefix = (cp0 != '\r' && cp0 != '\n' && !uc_is_alnum(cat0));
        if (can_be_prefix && np0 < len) {
            int32_t cp1; size_t np1; uint8_t cat1;
            peek_ucd_cp(s, np0, len, &cp1, &np1, &cat1);
            if (uc_is_o200k_word(cat1)) {
                if (cat0 != HALO_UC_MARK) {
                    size_t ep = try_o200k_word_from(s, np0, len, has_contr);
                    if (ep > 0) return ep;
                } else {
                    size_t p = np0, last_b = 0;
                    bool hit_ll = false;
                    while (p < len) {
                        peek_ucd_cp(s, p, len, &cp1, &np1, &cat1);
                        if (!uc_is_o200k_upper(cat1)) break;
                        if (cat1 == HALO_UC_LM_LO || cat1 == HALO_UC_MARK) last_b = np1;
                        p = np1;
                    }
                    if (p < len) {
                        peek_ucd_cp(s, p, len, &cp1, &np1, &cat1);
                        if (cat1 == HALO_UC_LL) {
                            hit_ll = true;
                            p = np1;
                            while (p < len) {
                                peek_ucd_cp(s, p, len, &cp1, &np1, &cat1);
                                if (!uc_is_o200k_lower(cat1)) break;
                                p = np1;
                            }
                        }
                    }
                    if (hit_ll) {
                        if (has_contr) p += match_contraction_ci_u(s, p, len);
                        return p;
                    }
                    if (last_b > 0) {
                        if (has_contr) last_b += match_contraction_ci_u(s, last_b, len);
                        return last_b;
                    }
                    size_t ep = np0;
                    if (has_contr) ep += match_contraction_ci_u(s, ep, len);
                    return ep;
                }
            }
        }
        if (uc_is_o200k_word(cat0)) {
            size_t ep = try_o200k_word_from(s, pos, len, has_contr);
            if (ep > 0) return ep;
        }
    } else {
        size_t start = pos;
        if (cp0 != '\r' && cp0 != '\n' && !uc_is_alnum(cat0) && np0 < len) {
            int32_t cp1; size_t np1; uint8_t cat1;
            peek_ucd_cp(s, np0, len, &cp1, &np1, &cat1);
            if (uc_is_letter(cat1)) start = np0;
        }
        if (start > pos || uc_is_letter(cat0)) {
            size_t p = start;
            int32_t c; size_t np; uint8_t cat;
            while (p < len) {
                peek_ucd_cp(s, p, len, &c, &np, &cat);
                if (!uc_is_letter(cat)) break;
                p = np;
            }
            return p;
        }
    }

    if (cat0 == HALO_UC_NUM) {
        size_t p = np0, cnt = 1;
        while (cnt < max_digits && p < len) {
            int32_t c; size_t np; uint8_t cat;
            peek_ucd_cp(s, p, len, &c, &np, &cat);
            if (cat != HALO_UC_NUM) break;
            p = np;
            ++cnt;
        }
        return p;
    }

    {
        size_t p = pos, pnp = np0;
        uint8_t pcat = cat0;
        if (cp0 == ' ' && np0 < len) {
            int32_t cp1; size_t np1; uint8_t cat1;
            peek_ucd_cp(s, np0, len, &cp1, &np1, &cat1);
            if (uc_is_punct(cat1)) { p = np0; pcat = cat1; pnp = np1; }
        }
        if (uc_is_punct(pcat)) {
            p = pnp;
            while (p < len) {
                int32_t c; size_t np; uint8_t cat;
                peek_ucd_cp(s, p, len, &c, &np, &cat);
                if (!uc_is_punct(cat)) break;
                p = np;
            }
            if (punct_slash) {
                while (p < len && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
            } else {
                while (p < len && (s[p] == '\r' || s[p] == '\n')) ++p;
            }
            return p;
        }
    }

    {
        size_t p = pos, last_crlf = len, prev_p = pos, ws_count = 0;
        while (p < len) {
            int32_t c; size_t np; uint8_t cat;
            peek_ucd_cp(s, p, len, &c, &np, &cat);
            if (cat != HALO_UC_WS) break;
            if (c == '\r' || c == '\n') last_crlf = p;
            prev_p = p;
            p = np;
            ++ws_count;
        }
        if (last_crlf != len) return last_crlf + 1;
        if (p == len) return p;
        if (ws_count > 1) return prev_p;
        return p;
    }
}

static inline bool check_span_fallback(const HaloBpeModel* model, const uint8_t* s, size_t start, size_t end) {
    if (!g_halo_ucd_ready || model->mode == HALO_MODE_BYTELEVEL_GPT2) return true;
    const bool need_nfc = (model->normalizer == HALO_NORM_NFC);
    size_t i = start;
    while (i < end) {
        if (s[i] < 0x80U) {
            ++i;
            continue;
        }
        size_t p = i;
        int32_t cp = decode_utf8_full_strict(s, end, &p);
        uint8_t entry = halo_ucd_lookup(cp);
        if ((entry & HALO_UC_CAT_MASK) == HALO_UC_FALLBACK || (need_nfc && (entry & HALO_UC_NFC_MAYBE) != 0)) {
            return true;
        }
        i = p;
    }
    return false;
}

HALO_INTERNAL HALO_NOINLINE size_t halo_scan_unicode_bl_piece(
    const HaloBpeModel* model,
    const uint8_t* s,
    size_t pos,
    size_t len,
    bool* out_has_fb
) {
    if (!g_halo_ucd_ready || model->mode == HALO_MODE_BYTELEVEL_GPT2) {
        *out_has_fb = true;
        return len;
    }
    /* Check the next codepoint (and any consumed non-ASCII codepoints) for unassigned/NFC fallback. */
    size_t ep = scan_unicode_bl_piece(s, pos, len, model->mode);
    if (HALO_UNLIKELY(ep <= pos)) ep = pos + 1;
    size_t check_end = ep;
    /* Also check 1 lookahead codepoint after ep in case an NFC combining mark follows an ASCII base char. */
    if (model->normalizer == HALO_NORM_NFC && check_end < len && s[check_end] >= 0x80U) {
        size_t p = check_end;
        int32_t cp = decode_utf8_full_strict(s, len, &p);
        uint8_t entry = halo_ucd_lookup(cp);
        if ((entry & HALO_UC_CAT_MASK) == HALO_UC_FALLBACK || (entry & HALO_UC_NFC_MAYBE) != 0) {
            *out_has_fb = true;
            return len;
        }
    }
    if (HALO_UNLIKELY(check_span_fallback(model, s, pos, check_end))) {
        *out_has_fb = true;
        return len;
    }
    return ep;
}
