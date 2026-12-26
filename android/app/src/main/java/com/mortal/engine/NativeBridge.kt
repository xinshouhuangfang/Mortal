package com.mortal.engine

/**
 * JNI 桥接：与 libmortal_android.so 中的 Rust 符号一一对应。
 * 类名必须保持 `com.mortal.engine.NativeBridge`（Rust 侧生成符号的前缀）。
 */
object NativeBridge {
    init {
        System.loadLibrary("mortal_android")
    }

    external fun nativeInit(seed1: Long, seed2: Long): Long
    external fun nativePoll(handle: Long): Int
    external fun nativeCanAct(handle: Long, player: Int): Boolean
    external fun nativeObs(handle: Long, player: Int, atKanSelect: Boolean): FloatArray
    external fun nativeMask(handle: Long, player: Int, atKanSelect: Boolean): FloatArray
    external fun nativeAct(handle: Long, player: Int, action: Int, kanTile: Int)
    external fun nativeScores(handle: Long): IntArray
    external fun nativeDestroy(handle: Long)
    external fun nativeObsRows(): Int
    external fun nativeObsCols(): Int
    external fun nativeActionSpace(): Int
    external fun nativeState(handle: Long, player: Int): String
    external fun nativeShanten(counts: IntArray, ln: Int): Int
}
