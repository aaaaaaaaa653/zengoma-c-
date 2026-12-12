
// Zengoma_v2.1: C++ Bitboard + Zobrist(64bit) + 最悪Negamax (Alpha-Beta) 最弱クラス将棋AI
// MSYS2 (MinGW-w64) 追加リンカ依存なし版
//
// ビルド例:
//   g++ -O3 -march=native -std=c++17 zengoma_v2.cpp -o zengoma_v2.exe
//   g++ -O3 -march=native -std=c++17 -static zengoma_v2.cpp -o zengoma_v2.exe

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <condition_variable>
#  include <mutex>
#  include <thread>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _MSC_VER
#  include <intrin.h>
#endif

namespace zengoma {

constexpr const char* ENGINE_NAME   = "Zengoma_v2";
constexpr const char* ENGINE_AUTHOR = "Zengoma_v2";
constexpr const char* HIRATE_SFEN   = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1";

constexpr int MAX_MOVES      = 600;
constexpr int MAX_PLY        = 64;
constexpr int MAX_MULTI_PV   = 600;
constexpr int SCORE_MATE     = 30000;
constexpr int SCORE_INF      = 32000;
constexpr int SCORE_ABORT    = 32500;
constexpr int DEFAULT_DEPTH  = 6;
constexpr int DEFAULT_HASH   = 64; // MB

// ============================================================================
// 軽量 Mutex ラッパー (Windows: CRITICAL_SECTION / 非Windows: std::mutex)
// ============================================================================
class SimpleMutex {
#ifdef _WIN32
    CRITICAL_SECTION cs_;
public:
    SimpleMutex() { InitializeCriticalSection(&cs_); }
    ~SimpleMutex() { DeleteCriticalSection(&cs_); }
    void lock() { EnterCriticalSection(&cs_); }
    void unlock() { LeaveCriticalSection(&cs_); }
#else
    std::mutex m_;
public:
    void lock() { m_.lock(); }
    void unlock() { m_.unlock(); }
#endif
    SimpleMutex(const SimpleMutex&) = delete;
    SimpleMutex& operator=(const SimpleMutex&) = delete;
};

struct SimpleLock {
    SimpleMutex& m;
    explicit SimpleLock(SimpleMutex& mtx) : m(mtx) { m.lock(); }
    ~SimpleLock() { m.unlock(); }
    SimpleLock(const SimpleLock&) = delete;
    SimpleLock& operator=(const SimpleLock&) = delete;
};

// ============================================================================
// ビット操作ヘルパー
// ============================================================================
inline int lsb64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanForward64(&idx, x);
    return static_cast<int>(idx);
#else
    return __builtin_ctzll(x);
#endif
}

inline int msb64(uint64_t x) {
#ifdef _MSC_VER
    unsigned long idx;
    _BitScanReverse64(&idx, x);
    return static_cast<int>(idx);
#else
    return 63 - __builtin_clzll(x);
#endif
}

inline int popcnt64(uint64_t x) {
#ifdef _MSC_VER
    return static_cast<int>(__popcnt64(x));
#else
    return __builtin_popcountll(x);
#endif
}

// ============================================================================
// 基本型・定数
// ============================================================================
enum Color : int { BLACK = 0, WHITE = 1, COLOR_NB = 2 };
inline Color operator~(Color c) { return static_cast<Color>(c ^ 1); }

enum PieceType : int {
    NO_PT = 0,
    FU = 1, KY = 2, KE = 3, GI = 4, KA = 5, HI = 6, KI = 7, OU = 8,
    TO = 9, NY = 10, NK = 11, NG = 12, UM = 13, RY = 14,
    PT_NB = 15
};

inline bool can_promote(PieceType pt) { return pt >= FU && pt <= HI; }
inline PieceType promote_pt(PieceType pt) { return static_cast<PieceType>(pt + 8); }
inline PieceType unpromote_pt(PieceType pt) {
    return (pt >= TO) ? static_cast<PieceType>(pt - 8) : pt;
}

enum Piece : int { NO_PIECE = 0 };
inline Piece make_piece(Color c, PieceType pt) {
    return static_cast<Piece>((static_cast<int>(c) << 4) | static_cast<int>(pt));
}
inline Color color_of(Piece p) { return static_cast<Color>(static_cast<int>(p) >> 4); }
inline PieceType type_of(Piece p) { return static_cast<PieceType>(static_cast<int>(p) & 15); }

constexpr PieceType HAND_PIECES[7] = { HI, KA, KI, GI, KE, KY, FU };

constexpr int SQ_NONE = 81;
inline int make_sq(int f, int r) { return f * 9 + r; }
inline int file_of(int sq) { return sq / 9; }
inline int rank_of(int sq) { return sq % 9; }

enum Dir : int {
    DIR_N = 0, DIR_S = 1, DIR_W = 2, DIR_E = 3,
    DIR_NW = 4, DIR_NE = 5, DIR_SW = 6, DIR_SE = 7,
    DIR_NB = 8
};

constexpr int PIECE_VALUES[PT_NB] = {
    0, 100, 300, 350, 450, 800, 900, 500, 0,
    500, 500, 500, 500, 1000, 1100
};
constexpr int HAND_VALUES[PT_NB] = {
    0, 105, 315, 368, 473, 840, 945, 525, 0,
    0, 0, 0, 0, 0, 0
};

// ============================================================================
// 2ワード・ビットボード (lo: sq 0..62 [1-7筋], hi: sq 63..80 [8-9筋])
// ============================================================================
constexpr uint64_t ALL_LO = (1ULL << 63) - 1;
constexpr uint64_t ALL_HI = (1ULL << 18) - 1;

struct BB {
    uint64_t lo, hi;

    constexpr BB() : lo(0), hi(0) {}
    constexpr BB(uint64_t l, uint64_t h) : lo(l), hi(h) {}

    bool empty() const { return (lo | hi) == 0; }
    explicit operator bool() const { return (lo | hi) != 0; }

    BB operator&(const BB& o) const { return BB(lo & o.lo, hi & o.hi); }
    BB operator|(const BB& o) const { return BB(lo | o.lo, hi | o.hi); }
    BB operator^(const BB& o) const { return BB(lo ^ o.lo, hi ^ o.hi); }
    BB operator~() const { return BB(lo ^ ALL_LO, hi ^ ALL_HI); }

    BB& operator&=(const BB& o) { lo &= o.lo; hi &= o.hi; return *this; }
    BB& operator|=(const BB& o) { lo |= o.lo; hi |= o.hi; return *this; }
    BB& operator^=(const BB& o) { lo ^= o.lo; hi ^= o.hi; return *this; }

    bool operator==(const BB& o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const BB& o) const { return lo != o.lo || hi != o.hi; }

    void set(int sq) {
        if (sq < 63) lo |= (1ULL << sq);
        else         hi |= (1ULL << (sq - 63));
    }
    void clear(int sq) {
        if (sq < 63) lo &= ~(1ULL << sq);
        else         hi &= ~(1ULL << (sq - 63));
    }
    bool test(int sq) const {
        return (sq < 63) ? ((lo >> sq) & 1ULL) : ((hi >> (sq - 63)) & 1ULL);
    }

    int lsb() const { return lo ? lsb64(lo) : (63 + lsb64(hi)); }
    int msb() const { return hi ? (63 + msb64(hi)) : msb64(lo); }

    int pop_lsb() {
        if (lo) {
            int s = lsb64(lo);
            lo &= lo - 1;
            return s;
        }
        int s = 63 + lsb64(hi);
        hi &= hi - 1;
        return s;
    }

    int popcount() const { return popcnt64(lo) + popcnt64(hi); }
};

inline BB sq_bb(int sq) {
    return (sq < 63) ? BB(1ULL << sq, 0) : BB(0, 1ULL << (sq - 63));
}

// ============================================================================
// 事前計算テーブル
// ============================================================================
BB ALL_BB(ALL_LO, ALL_HI);
BB FILE_BB[9];
BB RANK_BB[9];
BB PROM_ZONE[COLOR_NB];

BB PAWN_ATTACKS[COLOR_NB][81];
BB KNIGHT_ATTACKS[COLOR_NB][81];
BB SILVER_ATTACKS[COLOR_NB][81];
BB GOLD_ATTACKS[COLOR_NB][81];
BB KING_ATTACKS[81];

BB RAY_BB[DIR_NB][81];
BB ROOK_RAYS[81];
BB BISHOP_RAYS[81];
BB BETWEEN_BB[81][81];
BB LINE_BB[81][81];

uint64_t ZOBRIST_PIECE[COLOR_NB][PT_NB][81];
uint64_t ZOBRIST_HAND[COLOR_NB][PT_NB][19];
uint64_t ZOBRIST_TURN;

static uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

void init_tables() {
    for (int f = 0; f < 9; ++f) {
        FILE_BB[f] = BB();
        for (int r = 0; r < 9; ++r) FILE_BB[f].set(make_sq(f, r));
    }
    for (int r = 0; r < 9; ++r) {
        RANK_BB[r] = BB();
        for (int f = 0; f < 9; ++f) RANK_BB[r].set(make_sq(f, r));
    }
    PROM_ZONE[BLACK] = RANK_BB[0] | RANK_BB[1] | RANK_BB[2];
    PROM_ZONE[WHITE] = RANK_BB[6] | RANK_BB[7] | RANK_BB[8];

    auto add_step = [](BB& b, int f, int r, int df, int dr, int sign) {
        int nf = f + df;
        int nr = r + dr * sign;
        if (nf >= 0 && nf < 9 && nr >= 0 && nr < 9) {
            b.set(make_sq(nf, nr));
        }
    };

    const int gi_dirs[5][2] = {{-1,-1},{0,-1},{1,-1},{-1,1},{1,1}};
    const int ki_dirs[6][2] = {{-1,-1},{0,-1},{1,-1},{-1,0},{1,0},{0,1}};
    const int ou_dirs[8][2] = {{-1,-1},{0,-1},{1,-1},{-1,0},{1,0},{-1,1},{0,1},{1,1}};

    for (int sq = 0; sq < 81; ++sq) {
        int f = file_of(sq);
        int r = rank_of(sq);

        KING_ATTACKS[sq] = BB();
        for (auto& d : ou_dirs) add_step(KING_ATTACKS[sq], f, r, d[0], d[1], 1);

        for (int c = 0; c < 2; ++c) {
            int sign = (c == BLACK) ? 1 : -1;
            PAWN_ATTACKS[c][sq] = BB();
            add_step(PAWN_ATTACKS[c][sq], f, r, 0, -1, sign);

            KNIGHT_ATTACKS[c][sq] = BB();
            add_step(KNIGHT_ATTACKS[c][sq], f, r, -1, -2, sign);
            add_step(KNIGHT_ATTACKS[c][sq], f, r,  1, -2, sign);

            SILVER_ATTACKS[c][sq] = BB();
            for (auto& d : gi_dirs) add_step(SILVER_ATTACKS[c][sq], f, r, d[0], d[1], sign);

            GOLD_ATTACKS[c][sq] = BB();
            for (auto& d : ki_dirs) add_step(GOLD_ATTACKS[c][sq], f, r, d[0], d[1], sign);
        }
    }

    const int ray_df[DIR_NB] = { 0,  0, +1, -1, +1, -1, +1, -1 };
    const int ray_dr[DIR_NB] = {-1, +1,  0,  0, -1, -1, +1, +1 };

    for (int sq = 0; sq < 81; ++sq) {
        int f = file_of(sq);
        int r = rank_of(sq);
        for (int dir = 0; dir < DIR_NB; ++dir) {
            RAY_BB[dir][sq] = BB();
            int nf = f + ray_df[dir];
            int nr = r + ray_dr[dir];
            while (nf >= 0 && nf < 9 && nr >= 0 && nr < 9) {
                RAY_BB[dir][sq].set(make_sq(nf, nr));
                nf += ray_df[dir];
                nr += ray_dr[dir];
            }
        }
        ROOK_RAYS[sq]   = RAY_BB[DIR_N][sq] | RAY_BB[DIR_S][sq] | RAY_BB[DIR_W][sq] | RAY_BB[DIR_E][sq];
        BISHOP_RAYS[sq] = RAY_BB[DIR_NW][sq] | RAY_BB[DIR_NE][sq] | RAY_BB[DIR_SW][sq] | RAY_BB[DIR_SE][sq];
    }

    for (int s1 = 0; s1 < 81; ++s1) {
        for (int s2 = 0; s2 < 81; ++s2) {
            BETWEEN_BB[s1][s2] = BB();
            LINE_BB[s1][s2] = BB();
            if (s1 == s2) continue;
            int f1 = file_of(s1), r1 = rank_of(s1);
            int f2 = file_of(s2), r2 = rank_of(s2);
            int df = f2 - f1, dr = r2 - r1;
            int step_f = (df > 0) ? 1 : (df < 0 ? -1 : 0);
            int step_r = (dr > 0) ? 1 : (dr < 0 ? -1 : 0);
            if (df == 0 || dr == 0 || std::abs(df) == std::abs(dr)) {
                int f = f1 + step_f, r = r1 + step_r;
                while (f != f2 || r != r2) {
                    BETWEEN_BB[s1][s2].set(make_sq(f, r));
                    f += step_f;
                    r += step_r;
                }
                for (int k = -8; k <= 8; ++k) {
                    int lf = f1 + step_f * k;
                    int lr = r1 + step_r * k;
                    if (lf >= 0 && lf < 9 && lr >= 0 && lr < 9) {
                        LINE_BB[s1][s2].set(make_sq(lf, lr));
                    }
                }
            }
        }
    }

    uint64_t seed = 0x5A656E676F6D6132ULL;
    for (int c = 0; c < 2; ++c) {
        for (int pt = 0; pt < PT_NB; ++pt) {
            for (int sq = 0; sq < 81; ++sq) {
                ZOBRIST_PIECE[c][pt][sq] = (pt == NO_PT) ? 0ULL : splitmix64(seed);
            }
            for (int cnt = 0; cnt <= 18; ++cnt) {
                ZOBRIST_HAND[c][pt][cnt] = (pt == NO_PT || cnt == 0) ? 0ULL : splitmix64(seed);
            }
        }
    }
    ZOBRIST_TURN = splitmix64(seed);
}

inline BB ray_attack_pos(Dir dir, int sq, const BB& occ) {
    BB blockers = occ & RAY_BB[dir][sq];
    if (!blockers) return RAY_BB[dir][sq];
    return RAY_BB[dir][sq] ^ RAY_BB[dir][blockers.lsb()];
}

inline BB ray_attack_neg(Dir dir, int sq, const BB& occ) {
    BB blockers = occ & RAY_BB[dir][sq];
    if (!blockers) return RAY_BB[dir][sq];
    return RAY_BB[dir][sq] ^ RAY_BB[dir][blockers.msb()];
}

inline BB lance_attacks(Color c, int sq, const BB& occ) {
    return (c == BLACK) ? ray_attack_neg(DIR_N, sq, occ)
                        : ray_attack_pos(DIR_S, sq, occ);
}

inline BB rook_attacks(int sq, const BB& occ) {
    return ray_attack_neg(DIR_N, sq, occ)
         | ray_attack_pos(DIR_S, sq, occ)
         | ray_attack_pos(DIR_W, sq, occ)
         | ray_attack_neg(DIR_E, sq, occ);
}

inline BB bishop_attacks(int sq, const BB& occ) {
    return ray_attack_pos(DIR_NW, sq, occ)
         | ray_attack_neg(DIR_NE, sq, occ)
         | ray_attack_pos(DIR_SW, sq, occ)
         | ray_attack_neg(DIR_SE, sq, occ);
}

inline BB horse_attacks(int sq, const BB& occ) {
    return bishop_attacks(sq, occ) | KING_ATTACKS[sq];
}

inline BB dragon_attacks(int sq, const BB& occ) {
    return rook_attacks(sq, occ) | KING_ATTACKS[sq];
}

// ============================================================================
// Move エンコード (32bit)
// ============================================================================
using Move = uint32_t;
constexpr Move MOVE_NONE = 0;

inline Move make_move(int from, int to, PieceType pt, bool prom = false, PieceType cap = NO_PT) {
    return static_cast<uint32_t>(to)
         | (static_cast<uint32_t>(from) << 7)
         | (static_cast<uint32_t>(prom ? 1 : 0) << 14)
         | (static_cast<uint32_t>(pt) << 15)
         | (static_cast<uint32_t>(cap) << 19);
}

inline Move make_drop(int to, PieceType pt) {
    return make_move(SQ_NONE, to, pt, false, NO_PT);
}

inline int move_to(Move m) { return static_cast<int>(m & 0x7F); }
inline int move_from(Move m) { return static_cast<int>((m >> 7) & 0x7F); }
inline bool move_is_drop(Move m) { return move_from(m) == SQ_NONE; }
inline bool move_is_prom(Move m) { return ((m >> 14) & 1) != 0; }
inline PieceType move_pt(Move m) { return static_cast<PieceType>((m >> 15) & 0xF); }
inline PieceType move_cap(Move m) { return static_cast<PieceType>((m >> 19) & 0xF); }

inline char pt_to_sfen_char(PieceType pt) {
    switch (pt) {
        case FU: return 'P'; case KY: return 'L'; case KE: return 'N'; case GI: return 'S';
        case KA: return 'B'; case HI: return 'R'; case KI: return 'G'; case OU: return 'K';
        default: return '?';
    }
}

inline PieceType sfen_char_to_pt(char ch) {
    switch (ch) {
        case 'P': case 'p': return FU;
        case 'L': case 'l': return KY;
        case 'N': case 'n': return KE;
        case 'S': case 's': return GI;
        case 'G': case 'g': return KI;
        case 'B': case 'b': return KA;
        case 'R': case 'r': return HI;
        case 'K': case 'k': return OU;
        default: return NO_PT;
    }
}

inline std::string move_to_usi(Move m) {
    if (m == MOVE_NONE) return "resign";
    int to = move_to(m);
    int tf = file_of(to) + 1;
    char tr = static_cast<char>('a' + rank_of(to));
    if (move_is_drop(m)) {
        std::string s;
        s += pt_to_sfen_char(move_pt(m));
        s += '*';
        s += static_cast<char>('0' + tf);
        s += tr;
        return s;
    }
    int from = move_from(m);
    int ff = file_of(from) + 1;
    char fr = static_cast<char>('a' + rank_of(from));
    std::string s;
    s += static_cast<char>('0' + ff);
    s += fr;
    s += static_cast<char>('0' + tf);
    s += tr;
    if (move_is_prom(m)) s += '+';
    return s;
}

// ============================================================================
// 局面クラス (Position)
// ============================================================================
struct UndoInfo {
    uint64_t prev_key;
};

class Position {
public:
    Piece board_[81];
    BB piece_bb_[COLOR_NB][PT_NB];
    BB color_bb_[COLOR_NB];
    BB occ_;
    int hands_[COLOR_NB][PT_NB];
    int king_sq_[COLOR_NB];
    Color side_;
    uint64_t key_;
    int ply_count_;

    std::vector<uint64_t> key_history_;
    std::vector<bool> check_history_;

    Position() { set_sfen(HIRATE_SFEN); }

    Color side() const { return side_; }
    uint64_t key() const { return key_; }
    int king_sq(Color c) const { return king_sq_[c]; }
    const BB& occ() const { return occ_; }
    const BB& pieces(Color c) const { return color_bb_[c]; }
    const BB& pieces(Color c, PieceType pt) const { return piece_bb_[c][pt]; }

    BB gold_pieces(Color c) const {
        return piece_bb_[c][KI] | piece_bb_[c][TO] | piece_bb_[c][NY] | piece_bb_[c][NK] | piece_bb_[c][NG];
    }

    uint64_t compute_hash() const {
        uint64_t h = 0;
        for (int sq = 0; sq < 81; ++sq) {
            Piece p = board_[sq];
            if (p != NO_PIECE) {
                h ^= ZOBRIST_PIECE[color_of(p)][type_of(p)][sq];
            }
        }
        for (int c = 0; c < 2; ++c) {
            for (PieceType pt : HAND_PIECES) {
                h ^= ZOBRIST_HAND[c][pt][hands_[c][pt]];
            }
        }
        if (side_ == WHITE) h ^= ZOBRIST_TURN;
        return h;
    }

    void clear() {
        std::memset(board_, 0, sizeof(board_));
        for (int c = 0; c < 2; ++c) {
            color_bb_[c] = BB();
            for (int pt = 0; pt < PT_NB; ++pt) {
                piece_bb_[c][pt] = BB();
                hands_[c][pt] = 0;
            }
            king_sq_[c] = SQ_NONE;
        }
        occ_ = BB();
        side_ = BLACK;
        key_ = 0;
        ply_count_ = 0;
        key_history_.clear();
        check_history_.clear();
    }

    void put_piece(Color c, PieceType pt, int sq) {
        board_[sq] = make_piece(c, pt);
        piece_bb_[c][pt].set(sq);
        color_bb_[c].set(sq);
        occ_.set(sq);
        if (pt == OU) king_sq_[c] = sq;
    }

    void set_sfen(const std::string& sfen) {
        clear();
        std::istringstream iss(sfen);
        std::string board_str, turn_str, hand_str;
        int ply = 1;
        iss >> board_str >> turn_str >> hand_str;
        if (iss >> ply) {
            ply_count_ = std::max(0, ply - 1);
        }

        int r = 0, f = 8;
        for (size_t i = 0; i < board_str.size(); ++i) {
            char ch = board_str[i];
            if (ch == '/') {
                ++r;
                f = 8;
            } else if (ch >= '1' && ch <= '9') {
                f -= (ch - '0');
            } else if (ch == '+') {
                char p_ch = board_str[++i];
                Color c = (p_ch >= 'A' && p_ch <= 'Z') ? BLACK : WHITE;
                PieceType pt = promote_pt(sfen_char_to_pt(p_ch));
                put_piece(c, pt, make_sq(f, r));
                --f;
            } else {
                Color c = (ch >= 'A' && ch <= 'Z') ? BLACK : WHITE;
                PieceType pt = sfen_char_to_pt(ch);
                put_piece(c, pt, make_sq(f, r));
                --f;
            }
        }

        side_ = (turn_str == "w") ? WHITE : BLACK;

        if (hand_str != "-") {
            int num = 0;
            for (char ch : hand_str) {
                if (ch >= '0' && ch <= '9') {
                    num = num * 10 + (ch - '0');
                } else {
                    int cnt = (num > 0) ? num : 1;
                    num = 0;
                    Color c = (ch >= 'A' && ch <= 'Z') ? BLACK : WHITE;
                    PieceType pt = sfen_char_to_pt(ch);
                    hands_[c][pt] += cnt;
                }
            }
        }

        key_ = compute_hash();
        key_history_.push_back(key_);
        check_history_.push_back(in_check(side_));
    }

    Move usi_to_move(const std::string& s) const {
        if (s.size() >= 4 && s[1] == '*') {
            PieceType pt = sfen_char_to_pt(s[0]);
            int tf = s[2] - '1';
            int tr = s[3] - 'a';
            return make_drop(make_sq(tf, tr), pt);
        }
        int ff = s[0] - '1';
        int fr = s[1] - 'a';
        int tf = s[2] - '1';
        int tr = s[3] - 'a';
        int from = make_sq(ff, fr);
        int to = make_sq(tf, tr);
        bool prom = (s.size() >= 5 && s[4] == '+');
        PieceType pt = type_of(board_[from]);
        PieceType cap = (board_[to] != NO_PIECE) ? type_of(board_[to]) : NO_PT;
        return make_move(from, to, pt, prom, cap);
    }

    void set_usi_position(const std::vector<std::string>& tokens) {
        if (tokens.empty()) return;
        size_t moves_idx = tokens.size();
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] == "moves") {
                moves_idx = i;
                break;
            }
        }
        if (tokens[0] == "startpos") {
            set_sfen(HIRATE_SFEN);
        } else if (tokens[0] == "sfen" && moves_idx >= 2) {
            std::string sfen;
            for (size_t i = 1; i < moves_idx; ++i) {
                if (i > 1) sfen += ' ';
                sfen += tokens[i];
            }
            set_sfen(sfen);
        }
        UndoInfo undo;
        for (size_t i = moves_idx + 1; i < tokens.size(); ++i) {
            Move m = usi_to_move(tokens[i]);
            do_move(m, undo);
            key_history_.push_back(key_);
            check_history_.push_back(in_check(side_));
        }
    }

    BB attackers_to(int sq, Color attacker, const BB& occ) const {
        Color opp = ~attacker;
        return (PAWN_ATTACKS[opp][sq] & piece_bb_[attacker][FU])
             | (KNIGHT_ATTACKS[opp][sq] & piece_bb_[attacker][KE])
             | (SILVER_ATTACKS[opp][sq] & piece_bb_[attacker][GI])
             | (GOLD_ATTACKS[opp][sq] & gold_pieces(attacker))
             | (KING_ATTACKS[sq] & (piece_bb_[attacker][OU] | piece_bb_[attacker][UM] | piece_bb_[attacker][RY]))
             | (lance_attacks(opp, sq, occ) & piece_bb_[attacker][KY])
             | (bishop_attacks(sq, occ) & (piece_bb_[attacker][KA] | piece_bb_[attacker][UM]))
             | (rook_attacks(sq, occ) & (piece_bb_[attacker][HI] | piece_bb_[attacker][RY]));
    }

    bool in_check(Color c) const {
        if (king_sq_[c] == SQ_NONE) return false;
        return static_cast<bool>(attackers_to(king_sq_[c], ~c, occ_));
    }

    BB slider_blockers(int ksq, Color attacker, Color pinned_side, const BB& occ) const {
        BB pinned;
        BB lance_ray = (pinned_side == BLACK) ? RAY_BB[DIR_N][ksq] : RAY_BB[DIR_S][ksq];
        BB snipers = (ROOK_RAYS[ksq] & (piece_bb_[attacker][HI] | piece_bb_[attacker][RY]))
                   | (BISHOP_RAYS[ksq] & (piece_bb_[attacker][KA] | piece_bb_[attacker][UM]))
                   | (lance_ray & piece_bb_[attacker][KY]);

        while (snipers) {
            int s_sq = snipers.pop_lsb();
            BB b = BETWEEN_BB[ksq][s_sq] & occ;
            if (b && b.popcount() == 1) {
                pinned |= (b & color_bb_[pinned_side]);
            }
        }
        return pinned;
    }

    void do_move(Move m, UndoInfo& undo) {
        undo.prev_key = key_;
        Color us = side_;
        Color them = ~us;
        int to = move_to(m);
        PieceType pt = move_pt(m);

        if (move_is_drop(m)) {
            int cnt = hands_[us][pt];
            key_ ^= ZOBRIST_HAND[us][pt][cnt];
            hands_[us][pt] = cnt - 1;
            key_ ^= ZOBRIST_HAND[us][pt][cnt - 1];

            board_[to] = make_piece(us, pt);
            piece_bb_[us][pt].set(to);
            color_bb_[us].set(to);
            occ_.set(to);
            key_ ^= ZOBRIST_PIECE[us][pt][to];
        } else {
            int from = move_from(m);
            board_[from] = NO_PIECE;
            piece_bb_[us][pt].clear(from);
            color_bb_[us].clear(from);
            occ_.clear(from);
            key_ ^= ZOBRIST_PIECE[us][pt][from];

            PieceType cap = move_cap(m);
            if (cap != NO_PT) {
                piece_bb_[them][cap].clear(to);
                color_bb_[them].clear(to);
                key_ ^= ZOBRIST_PIECE[them][cap][to];

                PieceType unprom = unpromote_pt(cap);
                int cnt = hands_[us][unprom];
                key_ ^= ZOBRIST_HAND[us][unprom][cnt];
                hands_[us][unprom] = cnt + 1;
                key_ ^= ZOBRIST_HAND[us][unprom][cnt + 1];
            } else {
                occ_.set(to);
            }

            PieceType new_pt = move_is_prom(m) ? promote_pt(pt) : pt;
            board_[to] = make_piece(us, new_pt);
            piece_bb_[us][new_pt].set(to);
            color_bb_[us].set(to);
            key_ ^= ZOBRIST_PIECE[us][new_pt][to];

            if (pt == OU) king_sq_[us] = to;
        }

        side_ = them;
        key_ ^= ZOBRIST_TURN;
        ++ply_count_;
    }

    void undo_move(Move m, const UndoInfo& undo) {
        Color them = side_;
        Color us = ~them;
        side_ = us;
        --ply_count_;
        key_ = undo.prev_key;

        int to = move_to(m);
        PieceType pt = move_pt(m);

        if (move_is_drop(m)) {
            board_[to] = NO_PIECE;
            piece_bb_[us][pt].clear(to);
            color_bb_[us].clear(to);
            occ_.clear(to);
            hands_[us][pt]++;
        } else {
            int from = move_from(m);
            PieceType new_pt = move_is_prom(m) ? promote_pt(pt) : pt;
            piece_bb_[us][new_pt].clear(to);
            color_bb_[us].clear(to);

            PieceType cap = move_cap(m);
            if (cap != NO_PT) {
                board_[to] = make_piece(them, cap);
                piece_bb_[them][cap].set(to);
                color_bb_[them].set(to);
                hands_[us][unpromote_pt(cap)]--;
            } else {
                board_[to] = NO_PIECE;
                occ_.clear(to);
            }

            board_[from] = make_piece(us, pt);
            piece_bb_[us][pt].set(from);
            color_bb_[us].set(from);
            occ_.set(from);

            if (pt == OU) king_sq_[us] = from;
        }
    }

    bool is_uchifuzume(Color us, int to) const {
        Color them = ~us;
        int opp_ksq = king_sq_[them];
        BB occ_after = occ_ | sq_bb(to);

        BB escapes = KING_ATTACKS[opp_ksq] & ~color_bb_[them];
        while (escapes) {
            int esc = escapes.pop_lsb();
            if (!attackers_to(esc, us, occ_after)) {
                return false;
            }
        }

        BB recap = attackers_to(to, them, occ_) & ~sq_bb(opp_ksq);
        if (recap) {
            BB opp_pinned = slider_blockers(opp_ksq, us, them, occ_);
            while (recap) {
                int rsq = recap.pop_lsb();
                if (!opp_pinned.test(rsq) || LINE_BB[opp_ksq][rsq].test(to)) {
                    return false;
                }
            }
        }
        return true;
    }

    template <bool CAPTURES_ONLY = false>
    int generate_moves(Move* moves) const {
        int n = 0;
        Color us = side_;
        Color them = ~us;
        int ksq = king_sq_[us];
        BB checkers = (ksq != SQ_NONE) ? attackers_to(ksq, them, occ_) : BB();
        int num_checkers = checkers.popcount();
        BB pinned = (ksq != SQ_NONE) ? slider_blockers(ksq, them, us, occ_) : BB();

        auto push_board_move = [&](int from, int to, PieceType pt, PieceType cap) {
            bool prom_zone = PROM_ZONE[us].test(from) || PROM_ZONE[us].test(to);
            bool can_prom = can_promote(pt) && prom_zone;
            int r = rank_of(to);
            bool must_prom = false;
            if (us == BLACK) {
                if ((pt == FU || pt == KY) && r == 0) must_prom = true;
                else if (pt == KE && r <= 1) must_prom = true;
            } else {
                if ((pt == FU || pt == KY) && r == 8) must_prom = true;
                else if (pt == KE && r >= 7) must_prom = true;
            }

            if (can_prom) {
                if constexpr (CAPTURES_ONLY) {
                    if (cap != NO_PT || pt == FU || pt == KA || pt == HI) {
                        moves[n++] = make_move(from, to, pt, true, cap);
                    }
                    if (!must_prom && cap != NO_PT) {
                        moves[n++] = make_move(from, to, pt, false, cap);
                    }
                } else {
                    moves[n++] = make_move(from, to, pt, true, cap);
                    if (!must_prom) moves[n++] = make_move(from, to, pt, false, cap);
                }
            } else {
                if constexpr (CAPTURES_ONLY) {
                    if (cap != NO_PT) moves[n++] = make_move(from, to, pt, false, cap);
                } else {
                    moves[n++] = make_move(from, to, pt, false, cap);
                }
            }
        };

        if (ksq != SQ_NONE) {
            BB occ_no_king = occ_ ^ sq_bb(ksq);
            BB king_targets = KING_ATTACKS[ksq] & ~color_bb_[us];
            if constexpr (CAPTURES_ONLY) {
                if (num_checkers == 0) king_targets &= color_bb_[them];
            }
            while (king_targets) {
                int to = king_targets.pop_lsb();
                if (!attackers_to(to, them, occ_no_king)) {
                    PieceType cap = (board_[to] != NO_PIECE) ? type_of(board_[to]) : NO_PT;
                    moves[n++] = make_move(ksq, to, OU, false, cap);
                }
            }
        }

        if (num_checkers >= 2) return n;

        BB target_mask = ~color_bb_[us];
        BB drop_mask = ~occ_;
        if (num_checkers == 1) {
            int checker_sq = checkers.lsb();
            target_mask = sq_bb(checker_sq) | BETWEEN_BB[ksq][checker_sq];
            drop_mask = BETWEEN_BB[ksq][checker_sq];
        }

        auto piece_attacks = [&](PieceType pt, int sq) -> BB {
            switch (pt) {
                case FU: return PAWN_ATTACKS[us][sq];
                case KE: return KNIGHT_ATTACKS[us][sq];
                case GI: return SILVER_ATTACKS[us][sq];
                case KI: case TO: case NY: case NK: case NG: return GOLD_ATTACKS[us][sq];
                case KY: return lance_attacks(us, sq, occ_);
                case KA: return bishop_attacks(sq, occ_);
                case HI: return rook_attacks(sq, occ_);
                case UM: return horse_attacks(sq, occ_);
                case RY: return dragon_attacks(sq, occ_);
                default: return BB();
            }
        };

        BB movers = color_bb_[us] & ~piece_bb_[us][OU];
        while (movers) {
            int from = movers.pop_lsb();
            PieceType pt = type_of(board_[from]);
            BB att = piece_attacks(pt, from) & target_mask;
            if constexpr (CAPTURES_ONLY) {
                if (num_checkers == 0) {
                    if (pt == FU || pt == KA || pt == HI) {
                        att &= (color_bb_[them] | PROM_ZONE[us] |
                                (PROM_ZONE[us].test(from) ? ALL_BB : BB()));
                    } else {
                        att &= color_bb_[them];
                    }
                }
            }
            if (pinned.test(from)) {
                att &= LINE_BB[ksq][from];
            }
            while (att) {
                int to = att.pop_lsb();
                PieceType cap = (board_[to] != NO_PIECE) ? type_of(board_[to]) : NO_PT;
                push_board_move(from, to, pt, cap);
            }
        }

        if constexpr (CAPTURES_ONLY) {
            if (num_checkers == 0) return n;
        }
        if (!drop_mask) return n;

        int opp_ksq = king_sq_[them];
        int uchifu_sq = SQ_NONE;
        if (opp_ksq != SQ_NONE) {
            int kr = rank_of(opp_ksq);
            int kf = file_of(opp_ksq);
            if (us == BLACK && kr < 8) uchifu_sq = make_sq(kf, kr + 1);
            else if (us == WHITE && kr > 0) uchifu_sq = make_sq(kf, kr - 1);
        }

        for (PieceType pt : HAND_PIECES) {
            if (hands_[us][pt] <= 0) continue;
            BB valid_drop = drop_mask;
            if (pt == FU) {
                valid_drop &= (us == BLACK) ? ~RANK_BB[0] : ~RANK_BB[8];
                for (int f = 0; f < 9; ++f) {
                    if (piece_bb_[us][FU] & FILE_BB[f]) {
                        valid_drop &= ~FILE_BB[f];
                    }
                }
            } else if (pt == KY) {
                valid_drop &= (us == BLACK) ? ~RANK_BB[0] : ~RANK_BB[8];
            } else if (pt == KE) {
                valid_drop &= (us == BLACK) ? ~(RANK_BB[0] | RANK_BB[1]) : ~(RANK_BB[7] | RANK_BB[8]);
            }

            while (valid_drop) {
                int to = valid_drop.pop_lsb();
                if (pt == FU && to == uchifu_sq && is_uchifuzume(us, to)) {
                    continue;
                }
                moves[n++] = make_drop(to, pt);
            }
        }

        return n;
    }

    int check_repetition(int search_ply_base) const {
        int n = static_cast<int>(key_history_.size());
        if (n < 5) return 0;
        uint64_t cur = key_history_.back();
        int count = 0;
        bool us_continuous_check = true;
        bool them_continuous_check = true;

        for (int i = n - 3; i >= 0; i -= 2) {
            if (!check_history_[i + 1]) us_continuous_check = false;
            if (!check_history_[i + 2]) them_continuous_check = false;
            if (key_history_[i] == cur) {
                ++count;
                if (i >= search_ply_base || count >= 3) {
                    if (us_continuous_check) return 2;
                    if (them_continuous_check) return 3;
                    return 1;
                }
            }
        }
        return 0;
    }
};

// ============================================================================
// 逆評価関数 (手番側が最弱=駒損・危険なほどプラス / 完全ゼロサム対称)
// ============================================================================
int evaluate_reverse(const Position& pos, bool prefer_blunder) {
    Color us = pos.side();
    Color them = ~us;

    int material = 0;
    for (int pt = FU; pt < PT_NB; ++pt) {
        if (pt == OU) continue;
        int v = PIECE_VALUES[pt];
        material += (pos.pieces(us, static_cast<PieceType>(pt)).popcount()
                   - pos.pieces(them, static_cast<PieceType>(pt)).popcount()) * v;
    }

    for (PieceType pt : HAND_PIECES) {
        material += (pos.hands_[us][pt] - pos.hands_[them][pt]) * HAND_VALUES[pt];
    }

    int score = -material;

    if (prefer_blunder) {
        auto side_blunder_bonus = [&](Color c) -> int {
            Color opp = ~c;
            int bonus = 0;

            BB pieces_no_king = pos.pieces(c) & ~pos.pieces(c, OU);
            while (pieces_no_king) {
                int sq = pieces_no_king.pop_lsb();
                if (pos.attackers_to(sq, opp, pos.occ())) {
                    int val = PIECE_VALUES[type_of(pos.board_[sq])];
                    if (pos.attackers_to(sq, c, pos.occ())) {
                        bonus += (val * 20) / 100;
                    } else {
                        bonus += (val * 60) / 100;
                    }
                }
            }

            int ksq = pos.king_sq(c);
            if (ksq != SQ_NONE) {
                int kr = rank_of(ksq);
                int advance = (c == BLACK) ? (8 - kr) : kr;
                bonus += advance * 3;
                bonus += pos.attackers_to(ksq, opp, pos.occ()).popcount() * 15;
                BB ring = KING_ATTACKS[ksq];
                while (ring) {
                    int nsq = ring.pop_lsb();
                    bonus += pos.attackers_to(nsq, opp, pos.occ()).popcount() * 4;
                    bonus -= pos.attackers_to(nsq, c, pos.occ()).popcount() * 2;
                }
            }
            return bonus;
        };

        score += side_blunder_bonus(us);
        score -= side_blunder_bonus(them);
    }

    return score;
}

// ============================================================================
// 置換表 (Transposition Table, Zobrist 64bit)
// ============================================================================
enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

struct TTEntry {
    uint64_t key;
    Move move;
    int16_t score;
    int8_t depth;
    uint8_t flag_age;
};

class TranspositionTable {
public:
    std::vector<TTEntry> table_;
    uint8_t age_ = 0;

    TranspositionTable(size_t mb = DEFAULT_HASH) { resize(mb); }

    void resize(size_t mb) {
        size_t bytes = mb * 1024ULL * 1024ULL;
        size_t cnt = std::max<size_t>(1024, bytes / sizeof(TTEntry));
        size_t pow2 = 1;
        while ((pow2 << 1) <= cnt) pow2 <<= 1;
        table_.assign(pow2, TTEntry{0, MOVE_NONE, 0, 0, 0});
    }

    void clear() {
        std::fill(table_.begin(), table_.end(), TTEntry{0, MOVE_NONE, 0, 0, 0});
        age_ = 0;
    }

    void new_search() { age_ = (age_ + 1) & 0x3F; }

    TTEntry* probe(uint64_t key) {
        return &table_[key & (table_.size() - 1)];
    }

    void store(uint64_t key, Move move, int score, int depth, TTFlag flag, int ply) {
        TTEntry* e = probe(key);
        uint8_t old_age = e->flag_age >> 2;
        if (e->key == 0 || old_age != age_ || depth >= e->depth || flag == TT_EXACT) {
            if (score > SCORE_MATE - 1000) score += ply;
            else if (score < -SCORE_MATE + 1000) score -= ply;
            e->key = key;
            if (move != MOVE_NONE || e->key != key) e->move = move;
            e->score = static_cast<int16_t>(score);
            e->depth = static_cast<int8_t>(depth);
            e->flag_age = static_cast<uint8_t>((age_ << 2) | (flag & 3));
        }
    }

    int hashfull() const {
        size_t sample = std::min<size_t>(1000, table_.size());
        int used = 0;
        for (size_t i = 0; i < sample; ++i) {
            if (table_[i].key != 0 && (table_[i].flag_age >> 2) == age_) ++used;
        }
        return used;
    }
};

// ============================================================================
// 探索エンジン (全ノード最悪 Negamax + PVS + QSearch + 反復深化 + MultiPV)
// ============================================================================
struct SearchOptions {
    bool prefer_blunder = true;
    int multi_pv = 1;
    int depth = DEFAULT_DEPTH;
    size_t hash_mb = DEFAULT_HASH;
};

struct PVResult {
    Move move = MOVE_NONE;
    int score = 0;
    std::vector<Move> pv;
};

class Searcher {
public:
    TranspositionTable tt_;
    std::atomic<bool> stop_flag_{false};
    uint64_t nodes_ = 0;
    int search_ply_base_ = 0;
    bool prefer_blunder_ = true;

    Move killers_[MAX_PLY][2];
    int history_[COLOR_NB][82][81];
    Move pv_table_[MAX_PLY][MAX_PLY];
    int pv_len_[MAX_PLY];

    std::mt19937_64 rng_;

    Searcher() : tt_(DEFAULT_HASH) {
        uint64_t t = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        uint64_t addr = reinterpret_cast<uintptr_t>(this);
        uint64_t s = t ^ (addr * 0x9e3779b97f4a7c15ULL);
        rng_.seed(splitmix64(s));
    }

    void clear_heuristics() {
        std::memset(killers_, 0, sizeof(killers_));
        std::memset(history_, 0, sizeof(history_));
    }

    int score_move(Color us, Move m, Move tt_move, int ply) const {
        if (m == tt_move) return 10000000;
        PieceType cap = move_cap(m);
        PieceType pt = move_pt(m);
        bool prom = move_is_prom(m);

        if (cap == NO_PT && !prom) {
            if (ply < MAX_PLY) {
                if (m == killers_[ply][0]) return 5000000;
                if (m == killers_[ply][1]) return 4000000;
            }
            return 1000000 + history_[us][move_from(m)][move_to(m)];
        }

        int score = 500000;
        if (cap != NO_PT) {
            score -= PIECE_VALUES[cap] * 16 - PIECE_VALUES[pt];
        }
        if (prom) {
            score -= (PIECE_VALUES[promote_pt(pt)] - PIECE_VALUES[pt]);
        }
        return score;
    }

    int qsearch(Position& pos, int alpha, int beta, int ply) {
        if (stop_flag_.load(std::memory_order_relaxed)) return SCORE_ABORT;
        if ((++nodes_ & 1023ULL) == 0) {
            if (stop_flag_.load(std::memory_order_relaxed)) return SCORE_ABORT;
        }
        if (ply >= MAX_PLY - 1) return evaluate_reverse(pos, prefer_blunder_);

        bool in_chk = pos.in_check(pos.side());
        if (!in_chk) {
            int stand_pat = evaluate_reverse(pos, prefer_blunder_);
            if (stand_pat >= beta) return stand_pat;
            if (stand_pat > alpha) alpha = stand_pat;
        }

        Move moves[MAX_MOVES];
        int n = pos.generate_moves<true>(moves);
        if (in_chk && n == 0) {
            return SCORE_MATE - ply;
        }

        int scores[MAX_MOVES];
        Color us = pos.side();
        for (int i = 0; i < n; ++i) scores[i] = score_move(us, moves[i], MOVE_NONE, ply);

        UndoInfo undo;
        for (int i = 0; i < n; ++i) {
            int best_i = i;
            for (int j = i + 1; j < n; ++j) {
                if (scores[j] > scores[best_i]) best_i = j;
            }
            std::swap(moves[i], moves[best_i]);
            std::swap(scores[i], scores[best_i]);

            Move m = moves[i];
            pos.do_move(m, undo);
            pos.key_history_.push_back(pos.key());
            pos.check_history_.push_back(pos.in_check(pos.side()));

            int sc = -qsearch(pos, -beta, -alpha, ply + 1);

            pos.key_history_.pop_back();
            pos.check_history_.pop_back();
            pos.undo_move(m, undo);

            if (stop_flag_.load(std::memory_order_relaxed)) return SCORE_ABORT;

            if (sc >= beta) return sc;
            if (sc > alpha) alpha = sc;
        }
        return alpha;
    }

    int negamax(Position& pos, int depth, int alpha, int beta, int ply, bool cut_node) {
        pv_len_[ply] = ply;
        if (stop_flag_.load(std::memory_order_relaxed)) return SCORE_ABORT;
        if ((++nodes_ & 1023ULL) == 0) {
            if (stop_flag_.load(std::memory_order_relaxed)) return SCORE_ABORT;
        }

        if (ply > 0) {
            int rep = pos.check_repetition(search_ply_base_);
            if (rep == 1) return 0;
            if (rep == 2) return -SCORE_MATE + ply;
            if (rep == 3) return SCORE_MATE - ply;
        }

        if (ply >= MAX_PLY - 1) return evaluate_reverse(pos, prefer_blunder_);

        bool in_chk = pos.in_check(pos.side());
        if (in_chk && depth < MAX_PLY - 1) ++depth;

        if (depth <= 0) {
            return qsearch(pos, alpha, beta, ply);
        }

        bool pv_node = (beta - alpha > 1);
        uint64_t key = pos.key();
        TTEntry* tte = tt_.probe(key);
        Move tt_move = MOVE_NONE;

        if (tte->key == key) {
            tt_move = tte->move;
            if (!pv_node && tte->depth >= depth) {
                int tt_sc = tte->score;
                if (tt_sc > SCORE_MATE - 1000) tt_sc -= ply;
                else if (tt_sc < -SCORE_MATE + 1000) tt_sc += ply;
                uint8_t flag = tte->flag_age & 3;
                if (flag == TT_EXACT) return tt_sc;
                if (flag == TT_LOWER && tt_sc >= beta) return tt_sc;
                if (flag == TT_UPPER && tt_sc <= alpha) return tt_sc;
            }
        }

        Move moves[MAX_MOVES];
        int n = pos.generate_moves<false>(moves);
        if (n == 0) {
            return SCORE_MATE - ply;
        }

        int scores[MAX_MOVES];
        Color us = pos.side();
        for (int i = 0; i < n; ++i) scores[i] = score_move(us, moves[i], tt_move, ply);

        int orig_alpha = alpha;
        Move best_move = MOVE_NONE;
        int best_score = -SCORE_INF;
        UndoInfo undo;

        for (int i = 0; i < n; ++i) {
            int best_i = i;
            for (int j = i + 1; j < n; ++j) {
                if (scores[j] > scores[best_i]) best_i = j;
            }
            std::swap(moves[i], moves[best_i]);
            std::swap(scores[i], scores[best_i]);

            Move m = moves[i];
            bool is_quiet = (move_cap(m) == NO_PT && !move_is_prom(m));

            pos.do_move(m, undo);
            pos.key_history_.push_back(pos.key());
            pos.check_history_.push_back(pos.in_check(pos.side()));

            int sc;
            if (i == 0) {
                sc = -negamax(pos, depth - 1, -beta, -alpha, ply + 1, !pv_node && cut_node);
            } else {
                int r = 0;
                if (depth >= 3 && i >= 4 && is_quiet && !in_chk && !pos.in_check(pos.side())) {
                    r = (i >= 10 && depth >= 5) ? 2 : 1;
                }
                sc = -negamax(pos, depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
                if (sc > alpha && r > 0 && !stop_flag_.load(std::memory_order_relaxed)) {
                    sc = -negamax(pos, depth - 1, -alpha - 1, -alpha, ply + 1, true);
                }
                if (sc > alpha && sc < beta && !stop_flag_.load(std::memory_order_relaxed)) {
                    sc = -negamax(pos, depth - 1, -beta, -alpha, ply + 1, false);
                }
            }

            pos.key_history_.pop_back();
            pos.check_history_.pop_back();
            pos.undo_move(m, undo);

            if (stop_flag_.load(std::memory_order_relaxed)) return SCORE_ABORT;

            if (sc > best_score) {
                best_score = sc;
                best_move = m;
                if (sc > alpha) {
                    alpha = sc;
                    pv_table_[ply][ply] = m;
                    for (int k = ply + 1; k < pv_len_[ply + 1]; ++k) {
                        pv_table_[ply][k] = pv_table_[ply + 1][k];
                    }
                    pv_len_[ply] = pv_len_[ply + 1];

                    if (alpha >= beta) {
                        if (is_quiet && ply < MAX_PLY) {
                            if (killers_[ply][0] != m) {
                                killers_[ply][1] = killers_[ply][0];
                                killers_[ply][0] = m;
                            }
                            int& h = history_[us][move_from(m)][move_to(m)];
                            h = std::min(200000, h + depth * depth);
                        }
                        break;
                    }
                }
            }
        }

        TTFlag flag = (best_score <= orig_alpha) ? TT_UPPER
                    : (best_score >= beta)       ? TT_LOWER
                                                 : TT_EXACT;
        tt_.store(key, best_move, best_score, depth, flag, ply);
        return best_score;
    }

    template <typename InfoCallback>
    std::vector<PVResult> search(Position& pos, int target_depth, const SearchOptions& opt, InfoCallback on_info) {
        stop_flag_.store(false, std::memory_order_relaxed);
        prefer_blunder_ = opt.prefer_blunder;
        nodes_ = 0;
        tt_.new_search();
        clear_heuristics();
        search_ply_base_ = static_cast<int>(pos.key_history_.size());

        Move legal[MAX_MOVES];
        int total_legal = pos.generate_moves<false>(legal);
        if (total_legal == 0) return {};

        std::vector<Move> non_rep_moves;
        UndoInfo undo;
        for (int i = 0; i < total_legal; ++i) {
            pos.do_move(legal[i], undo);
            uint64_t next_key = pos.key();
            pos.undo_move(legal[i], undo);
            int cnt = 0;
            for (uint64_t k : pos.key_history_) {
                if (k == next_key) ++cnt;
            }
            if (cnt < 3) non_rep_moves.push_back(legal[i]);
        }

        std::vector<Move> root_moves = !non_rep_moves.empty()
            ? std::move(non_rep_moves)
            : std::vector<Move>(legal, legal + total_legal);

        std::shuffle(root_moves.begin(), root_moves.end(), rng_);

        int n_moves = static_cast<int>(root_moves.size());
        int multi_pv = std::max(1, std::min(opt.multi_pv, n_moves));

        std::vector<PVResult> completed_pvs;
        completed_pvs.push_back(PVResult{root_moves[0], 0, {root_moves[0]}});

        auto start_time = std::chrono::steady_clock::now();

        for (int depth = 1; depth <= target_depth; ++depth) {
            if (stop_flag_.load(std::memory_order_relaxed)) break;

            std::vector<PVResult> depth_pvs;
            depth_pvs.reserve(n_moves);
            bool aborted = false;

            for (int i = 0; i < n_moves; ++i) {
                Move m = root_moves[i];

                int alpha = -SCORE_INF;
                if (static_cast<int>(depth_pvs.size()) >= multi_pv) {
                    alpha = depth_pvs[multi_pv - 1].score - 1;
                }

                pos.do_move(m, undo);
                pos.key_history_.push_back(pos.key());
                pos.check_history_.push_back(pos.in_check(pos.side()));

                int sc;
                if (depth == 1) {
                    sc = -qsearch(pos, -SCORE_INF, -alpha, 1);
                } else {
                    if (alpha > -SCORE_INF) {
                        sc = -negamax(pos, depth - 1, -alpha - 1, -alpha, 1, true);
                        if (sc > alpha && !stop_flag_.load(std::memory_order_relaxed)) {
                            sc = -negamax(pos, depth - 1, -SCORE_INF, -alpha, 1, false);
                        }
                    } else {
                        sc = -negamax(pos, depth - 1, -SCORE_INF, SCORE_INF, 1, false);
                    }
                }

                std::vector<Move> pv_line;
                pv_line.push_back(m);
                if (depth > 1) {
                    for (int k = 1; k < pv_len_[1]; ++k) pv_line.push_back(pv_table_[1][k]);
                }

                pos.key_history_.pop_back();
                pos.check_history_.pop_back();
                pos.undo_move(m, undo);

                if (stop_flag_.load(std::memory_order_relaxed)) {
                    aborted = true;
                    break;
                }

                PVResult res{m, sc, std::move(pv_line)};
                depth_pvs.push_back(std::move(res));
                if (static_cast<int>(depth_pvs.size()) <= multi_pv || depth_pvs.back().score > depth_pvs[multi_pv - 1].score) {
                    std::stable_sort(depth_pvs.begin(), depth_pvs.end(),
                                     [](const PVResult& a, const PVResult& b) { return a.score > b.score; });
                }
            }

            if (aborted) {
                if (depth == 1 && !depth_pvs.empty()) {
                    std::stable_sort(depth_pvs.begin(), depth_pvs.end(),
                                     [](const PVResult& a, const PVResult& b) { return a.score > b.score; });
                    int keep = std::min(multi_pv, static_cast<int>(depth_pvs.size()));
                    depth_pvs.resize(keep);
                    completed_pvs = depth_pvs;
                }
                break;
            }

            std::stable_sort(depth_pvs.begin(), depth_pvs.end(),
                             [](const PVResult& a, const PVResult& b) { return a.score > b.score; });
            for (int i = 0; i < n_moves; ++i) {
                root_moves[i] = depth_pvs[i].move;
            }

            depth_pvs.resize(multi_pv);
            completed_pvs = depth_pvs;

            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start_time).count();
            on_info(depth, completed_pvs, nodes_, elapsed, tt_.hashfull());
        }

        return completed_pvs;
    }
};

// ============================================================================
// USI エンジンコントローラ (Win32 API / POSIX 非同期探索 + stdin 監視)
// ============================================================================
class USIEngine {
public:
    struct SearchTask {
        USIEngine* engine = nullptr;
        Position root_pos;
        int target_depth = 1;
        SearchOptions opt;
    };

    Position pos_;
    Searcher searcher_;
    SearchOptions opt_;
    SimpleMutex io_mtx_;
    SearchTask task_;

#ifdef _WIN32
    HANDLE thread_handle_ = nullptr;
    HANDLE wake_event_ = nullptr;

    USIEngine() {
        wake_event_ = CreateEventA(nullptr, TRUE, FALSE, nullptr);
    }
    ~USIEngine() {
        stop_and_join();
        if (wake_event_) CloseHandle(wake_event_);
    }
#else
    SimpleMutex state_mtx_;
    std::condition_variable cv_;
    std::mutex cv_mtx_;
    std::thread search_thread_;
    bool searching_ = false;
    bool wait_stop_ = false;

    ~USIEngine() {
        stop_and_join();
    }
#endif

    void print_line(const std::string& line) {
        SimpleLock lk(io_mtx_);
        std::cout << line << std::endl;
    }

    void run_search_worker(SearchTask& task) {
        auto pvs = searcher_.search(task.root_pos, task.target_depth, task.opt,
            [this, &task](int depth, const std::vector<PVResult>& results,
                          uint64_t nodes, int64_t ms, int hashfull) {
                int64_t nps = (ms > 0) ? (nodes * 1000 / ms) : nodes;
                for (size_t i = 0; i < results.size(); ++i) {
                    std::ostringstream oss;
                    oss << "info depth " << depth;
                    if (task.opt.multi_pv > 1) {
                        oss << " multipv " << (i + 1);
                    }
                    oss << " time " << ms
                        << " nodes " << nodes
                        << " nps " << nps
                        << " hashfull " << hashfull
                        << " score cp " << results[i].score
                        << " pv";
                    for (Move m : results[i].pv) {
                        oss << ' ' << move_to_usi(m);
                    }
                    print_line(oss.str());
                }
            });

#ifdef _WIN32
        WaitForSingleObject(wake_event_, INFINITE);
#else
        {
            std::unique_lock<std::mutex> lk(cv_mtx_);
            cv_.wait(lk, [this]() {
                return !wait_stop_ || searcher_.stop_flag_.load(std::memory_order_relaxed);
            });
            searching_ = false;
        }
#endif

        if (pvs.empty()) {
            print_line("bestmove resign");
        } else {
            print_line("bestmove " + move_to_usi(pvs[0].move));
        }
    }

#ifdef _WIN32
    static DWORD WINAPI search_thread_proc(LPVOID param) {
        auto* t = static_cast<SearchTask*>(param);
        t->engine->run_search_worker(*t);
        return 0;
    }
#endif

    void stop_and_join() {
#ifdef _WIN32
        if (thread_handle_ != nullptr) {
            searcher_.stop_flag_.store(true, std::memory_order_relaxed);
            SetEvent(wake_event_);
            WaitForSingleObject(thread_handle_, INFINITE);
            CloseHandle(thread_handle_);
            thread_handle_ = nullptr;
        }
#else
        {
            std::lock_guard<std::mutex> lk(cv_mtx_);
            if (!searching_) {
                if (search_thread_.joinable()) search_thread_.join();
                return;
            }
            wait_stop_ = false;
            searcher_.stop_flag_.store(true, std::memory_order_relaxed);
            cv_.notify_all();
        }
        if (search_thread_.joinable()) {
            search_thread_.join();
        }
#endif
    }

    void start_search(int target_depth, bool wait_stop) {
        stop_and_join();

        task_.engine = this;
        task_.root_pos = pos_;
        task_.target_depth = target_depth;
        task_.opt = opt_;
        searcher_.stop_flag_.store(false, std::memory_order_relaxed);

#ifdef _WIN32
        if (wait_stop) ResetEvent(wake_event_);
        else           SetEvent(wake_event_);
        thread_handle_ = CreateThread(nullptr, 0, search_thread_proc, &task_, 0, nullptr);
#else
        {
            std::lock_guard<std::mutex> lk(cv_mtx_);
            searching_ = true;
            wait_stop_ = wait_stop;
        }
        search_thread_ = std::thread([this]() {
            run_search_worker(task_);
        });
#endif
    }

    void notify_ponderhit() {
#ifdef _WIN32
        SetEvent(wake_event_);
#else
        std::lock_guard<std::mutex> lk(cv_mtx_);
        wait_stop_ = false;
        cv_.notify_all();
#endif
    }

    void run() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::istringstream iss(line);
            std::vector<std::string> tokens;
            std::string tok;
            while (iss >> tok) tokens.push_back(tok);
            if (tokens.empty()) continue;

            const std::string& cmd = tokens[0];

            if (cmd == "usi") {
                print_line(std::string("id name ") + ENGINE_NAME);
                print_line(std::string("id author ") + ENGINE_AUTHOR);
                print_line("option name PreferBlunder type check default true");
                print_line("option name MultiPV type spin default 1 min 1 max " + std::to_string(MAX_MULTI_PV));
                print_line("option name Depth type spin default " + std::to_string(DEFAULT_DEPTH) + " min 1 max " + std::to_string(MAX_PLY));
                print_line("option name Hash type spin default " + std::to_string(DEFAULT_HASH) + " min 1 max 4096");
                print_line("usiok");
            } else if (cmd == "setoption") {
                auto name_it = std::find(tokens.begin(), tokens.end(), "name");
                auto val_it  = std::find(tokens.begin(), tokens.end(), "value");
                if (name_it != tokens.end() && val_it != tokens.end() && name_it < val_it) {
                    std::string opt_name, opt_val;
                    for (auto it = name_it + 1; it != val_it; ++it) {
                        if (!opt_name.empty()) opt_name += ' ';
                        opt_name += *it;
                    }
                    for (auto it = val_it + 1; it != tokens.end(); ++it) {
                        if (!opt_val.empty()) opt_val += ' ';
                        opt_val += *it;
                    }
                    if (opt_name == "PreferBlunder") {
                        opt_.prefer_blunder = (opt_val == "true" || opt_val == "1");
                    } else if (opt_name == "MultiPV") {
                        opt_.multi_pv = std::max(1, std::min(MAX_MULTI_PV, std::stoi(opt_val)));
                    } else if (opt_name == "Depth") {
                        opt_.depth = std::max(1, std::min(MAX_PLY, std::stoi(opt_val)));
                    } else if (opt_name == "Hash") {
                        size_t mb = static_cast<size_t>(std::max(1, std::min(4096, std::stoi(opt_val))));
                        if (mb != opt_.hash_mb) {
                            stop_and_join();
                            opt_.hash_mb = mb;
                            searcher_.tt_.resize(mb);
                        }
                    }
                }
            } else if (cmd == "isready") {
                stop_and_join();
                searcher_.tt_.clear();
                print_line("readyok");
            } else if (cmd == "usinewgame") {
                stop_and_join();
                pos_.set_sfen(HIRATE_SFEN);
                searcher_.tt_.clear();
            } else if (cmd == "position") {
                stop_and_join();
                std::vector<std::string> args(tokens.begin() + 1, tokens.end());
                pos_.set_usi_position(args);
            } else if (cmd == "go") {
                if (tokens.size() >= 2 && tokens[1] == "mate") {
                    print_line("checkmate nomate");
                    continue;
                }
                bool is_infinite = false;
                bool is_ponder = false;
                int target_depth = -1;

                for (size_t i = 1; i < tokens.size(); ++i) {
                    if (tokens[i] == "infinite") is_infinite = true;
                    else if (tokens[i] == "ponder") is_ponder = true;
                    else if (tokens[i] == "depth" && i + 1 < tokens.size()) {
                        target_depth = std::max(1, std::min(MAX_PLY, std::stoi(tokens[i + 1])));
                        ++i;
                    }
                }

                bool wait_stop = is_infinite || is_ponder;
                if (target_depth < 0) {
                    target_depth = wait_stop ? MAX_PLY : opt_.depth;
                }
                start_search(target_depth, wait_stop);
            } else if (cmd == "stop") {
                stop_and_join();
            } else if (cmd == "ponderhit") {
                notify_ponderhit();
            } else if (cmd == "gameover") {
                stop_and_join();
            } else if (cmd == "quit") {
                stop_and_join();
                break;
            }
        }
    }
};

// ============================================================================
// テストモード (--test)
// ============================================================================
uint64_t perft(Position& pos, int depth) {
    Move moves[MAX_MOVES];
    int n = pos.generate_moves<false>(moves);
    if (depth == 1) return static_cast<uint64_t>(n);
    uint64_t nodes = 0;
    UndoInfo undo;
    for (int i = 0; i < n; ++i) {
        pos.do_move(moves[i], undo);
        assert(pos.key() == pos.compute_hash());
        nodes += perft(pos, depth - 1);
        pos.undo_move(moves[i], undo);
        assert(pos.key() == pos.compute_hash());
    }
    return nodes;
}

void run_self_test(int search_depth = 4, int max_moves = 512) {
    std::cout << "[TEST] Running Perft(1..4) from startpos...\n";
    Position p;
    const uint64_t expected[5] = { 0, 30ULL, 900ULL, 25470ULL, 719731ULL };
    for (int d = 1; d <= 4; ++d) {
        auto t0 = std::chrono::steady_clock::now();
        uint64_t n = perft(p, d);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        std::cout << "  perft(" << d << ") = " << n
                  << " (expected " << expected[d] << ", " << ms << " ms)\n";
        assert(n == expected[d]);
    }

    std::cout << "[TEST] Running Zengoma_v2 (Misere Negamax) self-play (depth=" << search_depth << ")...\n";
    Searcher searcher;
    SearchOptions opt;
    opt.depth = search_depth;
    opt.prefer_blunder = true;
    opt.multi_pv = 1;

    Position b;
    for (int ply = 1; ply <= max_moves; ++ply) {
        auto pvs = searcher.search(b, search_depth, opt, [](int, const std::vector<PVResult>&, uint64_t, int64_t, int){});
        if (pvs.empty()) {
            std::cout << "[TEST] Mated in " << b.ply_count_ << " moves! Winner: "
                      << (b.side() == BLACK ? "WHITE(-)" : "BLACK(+)") << "\n";
            return;
        }
        Move m = pvs[0].move;
        std::string usi = move_to_usi(m);
        assert(b.usi_to_move(usi) == m);

        UndoInfo undo;
        b.do_move(m, undo);
        b.key_history_.push_back(b.key());
        b.check_history_.push_back(b.in_check(b.side()));
        assert(b.key() == b.compute_hash());

        if (ply <= 20 || ply % 50 == 0) {
            std::cout << "  Move " << ply << ": " << usi
                      << " (reverse score: " << pvs[0].score
                      << ", nodes: " << searcher.nodes_ << ")\n";
        }
        int rep = 0;
        for (uint64_t k : b.key_history_) {
            if (k == b.key()) ++rep;
        }
        if (rep >= 4) {
            std::cout << "[TEST] Repetition draw in " << ply << " moves.\n";
            return;
        }
    }
    std::cout << "[TEST] Reached max moves (" << max_moves << ").\n";
}

} // namespace zengoma

int main(int argc, char* argv[]) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    zengoma::init_tables();

    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--test") {
            zengoma::run_self_test();
            return 0;
        }
    }

    zengoma::USIEngine engine;
    engine.run();
    return 0;
}
