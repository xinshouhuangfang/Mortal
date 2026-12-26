package com.mortal.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer

/**
 * ONNX Runtime 封装的 Mortal 策略模型。
 * 输入 obs (1,427,34) float32，输出 logits (1,46) float32。
 */
class Policy(private val env: OrtEnvironment, modelPath: String) {
    private val session: OrtSession = env.createSession(
        modelPath,
        OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            // 手机 CPU 上单线程反而更稳（模型很小，多线程调度开销更大）。
            setIntraOpNumThreads(1)
        },
    )

    /** 返回 46 个 logits（未做 mask）。 */
    fun logits(obs: FloatArray): FloatArray {
        val tensor = OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(obs),
            longArrayOf(1, OBS_ROWS.toLong(), OBS_COLS.toLong()),
        )
        tensor.use { t ->
            session.run(mapOf("obs" to t)).use { result ->
                val value = result.get(0).value
                return when (value) {
                    is Array<*> -> value[0] as FloatArray
                    is FloatArray -> value
                    else -> throw IllegalStateException("unexpected output type: ${value::class.java}")
                }
            }
        }
    }

    fun close() {
        session.close()
    }

    companion object {
        const val OBS_ROWS = 427
        const val OBS_COLS = 34
        const val ACTION_SPACE = 46
    }
}
