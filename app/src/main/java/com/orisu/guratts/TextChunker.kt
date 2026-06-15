package com.orisu.guratts

/**
 * Splits long input into model-friendly chunks (<= ~180 chars) at sentence
 * boundaries so synthesis stays fast and memory bounded. Each chunk is
 * synthesized + converted independently and the audio is concatenated.
 */
object TextChunker {
    private const val MAX = 180

    fun chunk(text: String): List<String> {
        val clean = text.replace("\n", " ").trim()
        if (clean.isEmpty()) return emptyList()
        val out = ArrayList<String>()
        val sb = StringBuilder()
        var i = 0
        while (i < clean.length) {
            val c = clean[i]
            sb.append(c)
            val atBoundary = c == '.' || c == '!' || c == '?' || c == ';' || c == ':'
            if ((atBoundary && sb.length >= 60) || sb.length >= MAX) {
                // try not to cut mid-word when hitting the hard limit
                if (sb.length >= MAX && i + 1 < clean.length && clean[i + 1] != ' ') {
                    while (i + 1 < clean.length && clean[i + 1] != ' ') {
                        i++
                        sb.append(clean[i])
                    }
                }
                out.add(sb.toString().trim())
                sb.setLength(0)
            }
            i++
        }
        if (sb.isNotBlank()) out.add(sb.toString().trim())
        return out.filter { it.isNotEmpty() }
    }
}
