package com.jarvis.comilla

/**
 * Token table plus greedy CTC detokenisation.
 *
 * File format (both languages): one "token id" pair per line, ids 1..N.
 * Model ids: 0 = CTC blank, 1..N = tokens, N+1 = eos.
 *  - English: sentence-piece units; a leading "▁" starts a new word.
 *  - Chinese: single characters, concatenated without spaces.
 */
class Vocab(text: String, private val language: Language) {

    /** units[id] for id in 1..N; index 0 unused. */
    val units: Array<String>

    init {
        val map = HashMap<Int, String>()
        for (line in text.lineSequence()) {
            if (line.isBlank()) continue
            val cut = line.lastIndexOf(' ')
            if (cut <= 0) continue
            val id = line.substring(cut + 1).trim().toIntOrNull() ?: continue
            map[id] = line.substring(0, cut)
        }
        val max = map.keys.maxOrNull() ?: 0
        units = Array(max + 1) { map[it] ?: "" }
    }

    /** Number of real tokens (excludes blank and eos). */
    val size: Int get() = units.size - 1

    /** Collapse repeats (blanks included), drop blank/unk/eos, detokenise, format. */
    fun decodeGreedy(logits: Array<FloatArray>): String {
        val sb = StringBuilder()
        var prev = -1
        for (frame in logits) {
            var best = 0
            var bestVal = frame[0]
            for (i in 1 until frame.size) {
                if (frame[i] > bestVal) { bestVal = frame[i]; best = i }
            }
            if (best == prev) continue
            prev = best
            if (best <= 0 || best >= units.size) continue
            val tok = units[best]
            if (tok.isEmpty() || tok == "<unk>") continue
            if (tok.startsWith("▁")) sb.append(' ').append(tok, 1, tok.length) else sb.append(tok)
        }
        return when (language) {
            Language.ENGLISH -> formatEnglish(sb.toString())
            Language.CHINESE -> sb.toString().replace("<space>", "").filterNot { it.isWhitespace() }
        }
    }

    companion object {
        /** Comilla's Language.format for English: lowercase, "I", capitalised start. */
        fun formatEnglish(raw: String): String {
            val words = raw.split(Regex("\\s+")).filter { it.isNotEmpty() }.map { it.lowercase() }
            if (words.isEmpty()) return ""
            val fixed = words.joinToString(" ") { w ->
                if (w == "i" || w.startsWith("i'")) "I" + w.substring(1) else w
            }
            return fixed.replaceFirstChar { it.uppercase() }
        }
    }
}
