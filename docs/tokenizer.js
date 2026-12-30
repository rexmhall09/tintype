/**
 * Exact client-side Byte-Level BPE tokenizer matching Hugging Face `tokenizers` `tokenizer.json`.
 * Supports standard ByteLevel, Digits(individual_digits=True), and non-special added tokens.
 * Zero external dependencies. Loads directly in any browser or Node.js runtime.
 */

const GPT2_PAT = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;
const DIGIT_SPLIT_PAT = /\d|[^\d]+/g;

function buildByteToUnicode() {
  const bs = [];
  for (let i = 33; i <= 126; i++) bs.push(i);
  for (let i = 161; i <= 172; i++) bs.push(i);
  for (let i = 174; i <= 255; i++) bs.push(i);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const b2u = new Map();
  const u2b = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    b2u.set(bs[i], ch);
    u2b.set(ch, bs[i]);
  }
  return { b2u, u2b };
}

const { b2u: BYTE_TO_UNICODE, u2b: UNICODE_TO_BYTE } = buildByteToUnicode();

function escapeRegExp(s) {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export class TintypeTokenizer {
  constructor(tokenizerJson, config = null) {
    this.vocab = tokenizerJson.model.vocab;
    this.idToToken = new Array(Object.keys(this.vocab).length);
    for (const [tok, id] of Object.entries(this.vocab)) {
      this.idToToken[id] = tok;
    }

    this.specialTokens = new Map();
    this.specialIdSet = new Set();
    this.addedNormal = new Map(); // content -> id for non-special added tokens (e.g., multi-space runs)
    this.addedNormalIds = new Map(); // id -> raw content

    if (Array.isArray(tokenizerJson.added_tokens)) {
      for (const entry of tokenizerJson.added_tokens) {
        if (entry.special) {
          this.specialTokens.set(entry.content, entry.id);
          this.specialIdSet.add(entry.id);
        } else {
          this.addedNormal.set(entry.content, entry.id);
          this.addedNormalIds.set(entry.id, entry.content);
        }
        this.idToToken[entry.id] = entry.content;
      }
    }

    if (this.addedNormal.size > 0) {
      const sorted = Array.from(this.addedNormal.keys()).sort((a, b) => b.length - a.length);
      this.addedNormalRegex = new RegExp(`(${sorted.map(escapeRegExp).join("|")})`, "g");
    } else {
      this.addedNormalRegex = null;
    }

    // Detect Digits(individual_digits=True) pre-tokenizer automatically
    const pt = tokenizerJson.pre_tokenizer;
    this.splitDigits = Boolean(
      pt &&
      pt.type === "Sequence" &&
      Array.isArray(pt.pretokenizers) &&
      pt.pretokenizers.some((p) => p.type === "Digits" && p.individual_digits)
    );

    this.padId = config?.pad_token_id ?? this.specialTokens.get("[PAD]") ?? this.specialTokens.get("<|pad|>") ?? 50283;
    this.bosId = config?.bos_token_id ?? this.specialTokens.get("[CLS]") ?? this.specialTokens.get("<|bos|>") ?? 50281;
    this.eosId = config?.eos_token_id ?? this.specialTokens.get("[SEP]") ?? this.specialTokens.get("<|eos|>") ?? 50282;
    this.maskId = config?.mask_token_id ?? this.specialTokens.get("[MASK]") ?? this.specialTokens.get("<|mask|>") ?? 50284;

    this.specialIdSet.add(this.padId);
    this.specialIdSet.add(this.bosId);
    this.specialIdSet.add(this.eosId);
    this.specialIdSet.add(this.maskId);

    this.bpeRanks = new Map();
    const merges = tokenizerJson.model.merges || [];
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      const key = Array.isArray(m) ? `${m[0]}\u0000${m[1]}` : m.replace(" ", "\u0000");
      this.bpeRanks.set(key, i);
    }

    this.cache = new Map();
    this.utf8Encoder = new TextEncoder();
    this.utf8Decoder = new TextDecoder("utf-8", { fatal: false });
  }

  _bpe(token) {
    if (this.cache.has(token)) return this.cache.get(token);
    let word = Array.from(token);
    if (word.length <= 1) return word;

    while (true) {
      let bestRank = Infinity;
      let bestPair = null;
      for (let i = 0; i < word.length - 1; i++) {
        const rank = this.bpeRanks.get(`${word[i]}\u0000${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPair = [word[i], word[i + 1]];
        }
      }
      if (!bestPair) break;

      const [first, second] = bestPair;
      const nextWord = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          nextWord.push(first + second);
          i += 2;
        } else {
          nextWord.push(word[i]);
          i += 1;
        }
      }
      word = nextWord;
      if (word.length === 1) break;
    }

    if (this.cache.size < 30000) this.cache.set(token, word);
    return word;
  }

  _encodePlain(text, ids) {
    const chunks = this.splitDigits ? (text.match(DIGIT_SPLIT_PAT) || []) : [text];
    for (const chunk of chunks) {
      const matches = chunk.match(GPT2_PAT) || [];
      for (const piece of matches) {
        const bytes = this.utf8Encoder.encode(piece);
        let mapped = "";
        for (let i = 0; i < bytes.length; i++) {
          mapped += BYTE_TO_UNICODE.get(bytes[i]);
        }
        const bpeTokens = this._bpe(mapped);
        for (const tok of bpeTokens) {
          const id = this.vocab[tok];
          if (id !== undefined) ids.push(id);
        }
      }
    }
  }

  encode(text) {
    if (!text) return [];
    const ids = [];
    if (!this.addedNormalRegex) {
      this._encodePlain(text, ids);
      return ids;
    }
    let last = 0;
    this.addedNormalRegex.lastIndex = 0;
    let m;
    while ((m = this.addedNormalRegex.exec(text)) !== null) {
      if (m.index > last) this._encodePlain(text.slice(last, m.index), ids);
      ids.push(this.addedNormal.get(m[0]));
      last = m.index + m[0].length;
    }
    if (last < text.length) this._encodePlain(text.slice(last), ids);
    return ids;
  }

  decode(ids) {
    const parts = [];
    let bytes = [];
    const flushBytes = () => {
      if (bytes.length > 0) {
        parts.push(this.utf8Decoder.decode(new Uint8Array(bytes)));
        bytes = [];
      }
    };
    for (const id of ids) {
      if (this.specialIdSet.has(id)) continue;
      if (this.addedNormalIds.has(id)) {
        flushBytes();
        parts.push(this.addedNormalIds.get(id));
        continue;
      }
      const tok = this.idToToken[id];
      if (!tok) continue;
      for (const ch of tok) {
        const b = UNICODE_TO_BYTE.get(ch);
        if (b !== undefined) bytes.push(b);
      }
    }
    flushBytes();
    return parts.join("");
  }

  decodePiece(id) {
    if (id === this.maskId) return "░";
    if (this.specialIdSet.has(id)) return "";
    return this.decode([id]);
  }
}
