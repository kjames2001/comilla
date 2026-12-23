package com.jarvis.comilla

/** Recognition language: which vocabulary asset and model file to use. */
enum class Language(val code: String, val label: String, val vocabAsset: String, val vocabSize: Int) {
    ENGLISH("en", "English", "unigram5000_units.txt", 5047),
    CHINESE("zh", "中文", "char_units.txt", 4468);

    /** CTC output width: blank + units + eos. */
    val odim: Int get() = vocabSize + 2

    val modelFile: String get() = "vsr_$code.onnx"

    companion object {
        fun from(code: String?): Language = entries.firstOrNull { it.code == code } ?: ENGLISH
    }
}
