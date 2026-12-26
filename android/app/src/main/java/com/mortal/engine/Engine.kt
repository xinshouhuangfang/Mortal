package com.mortal.engine

import org.json.JSONObject
import kotlin.math.max

/** 观测特征行索引（与 mortal/obs_layout.py 一致）。 */
object ObsLayout {
    const val TILES_SEEN_ROW = 400
    const val KAN_SELECT_ROW = 412
    const val PASS_TILE_ROW = 413
    const val LIVE_WAITS_ROW = 423
    const val SHANTEN_ROW = 424
    const val FAN_WAITS_ROW = 425
    const val V2_DISCARD_ROW = 426

    /**
     * 秩反射置换：每个花色内 1<->9 / 2<->8 … 对称，字牌不变。
     * 与 engine.py 的 _REFLECT_PERM 一致。
     */
    val REFLECT_PERM: IntArray = IntArray(34) { i ->
        if (i < 27) (i / 9) * 9 + (8 - i % 9) else i
    }
}

/** 解析自 nativeState 的 GUI 状态。 */
data class GameState(
    val tehai: List<Int>,
    val lastTsumo: Int,
    val kawa: List<List<Int>>,
    val fuuro: List<List<List<Int>>>,
    val fuuroFrom: List<List<Int>>,
    val handCounts: List<Int>,
    val canDiscard: Boolean,
    val canPon: Boolean,
    val canDaiminkan: Boolean,
    val canKakan: Boolean,
    val canAnkan: Boolean,
    val canTsumoAgari: Boolean,
    val canRonAgari: Boolean,
    val targetActor: Int,
    val tilesLeft: Int,
    val kyoku: Int,
    val honba: Int,
    val kyotaku: Int,
) {
    val canPass: Boolean get() = canPon || canDaiminkan || canRonAgari
    val canKan: Boolean get() = canDaiminkan || canKakan || canAnkan

    companion object {
        fun parse(json: String): GameState {
            val o = JSONObject(json)
            val cans = o.getJSONObject("cans")
            return GameState(
                tehai = jsonIntList(o.getJSONArray("tehai")),
                lastTsumo = o.optInt("last_tsumo", -1),
                kawa = (0 until 4).map { jsonIntList(o.getJSONArray("kawa").getJSONArray(it)) },
                fuuro = (0 until 4).map { seat ->
                    val a = o.getJSONArray("fuuro").getJSONArray(seat)
                    (0 until a.length()).map { jsonIntList(a.getJSONArray(it)) }
                },
                fuuroFrom = (0 until 4).map { seat ->
                    val a = o.getJSONArray("fuuro_from").getJSONArray(seat)
                    (0 until a.length()).map { a.optInt(it, -1) }
                },
                handCounts = jsonIntList(o.getJSONArray("hand_counts")),
                canDiscard = cans.getBoolean("can_discard"),
                canPon = cans.getBoolean("can_pon"),
                canDaiminkan = cans.getBoolean("can_daiminkan"),
                canKakan = cans.getBoolean("can_kakan"),
                canAnkan = cans.getBoolean("can_ankan"),
                canTsumoAgari = cans.getBoolean("can_tsumo_agari"),
                canRonAgari = cans.getBoolean("can_ron_agari"),
                targetActor = cans.getInt("target_actor"),
                tilesLeft = o.getInt("tiles_left"),
                kyoku = o.getInt("kyoku"),
                honba = o.getInt("honba"),
                kyotaku = o.getInt("kyotaku"),
            )
        }

        private fun jsonIntList(arr: org.json.JSONArray): List<Int> =
            (0 until arr.length()).map { arr.getInt(it) }
    }
}

/** 驱动一个 hanchan（单局）。人类坐东（seat 0），其余三家由模型控制。 */
class MortalGame(private val policy: Policy) {
    private var handle = 0L

    fun newGame(seed1: Long, seed2: Long) {
        destroy()
        handle = NativeBridge.nativeInit(seed1, seed2)
    }

    fun destroy() {
        if (handle != 0L) {
            NativeBridge.nativeDestroy(handle)
            handle = 0L
        }
    }

    fun isHumanTurn(): Boolean = NativeBridge.nativeCanAct(handle, 0)

    fun state(): GameState = GameState.parse(NativeBridge.nativeState(handle, 0))

    fun scores(): IntArray = NativeBridge.nativeScores(handle)

    /** 推进所有 AI 的动作，直到轮到人类或对局结束。返回 true=对局结束。 */
    fun advance(): Boolean {
        while (true) {
            val acting = (0..3).filter { NativeBridge.nativeCanAct(handle, it) }
            if (acting.isEmpty()) {
                return NativeBridge.nativePoll(handle) == 1
            }
            if (acting.contains(0)) return false
            for (p in acting) aiAct(p)
            if (NativeBridge.nativePoll(handle) == 1) return true
        }
    }

    /** 应用人类的动作，并推进 AI。返回 true=对局结束。 */
    fun humanAct(action: Int, kanTile: Int = -1): Boolean {
        NativeBridge.nativeAct(handle, 0, action, kanTile)
        // 先 poll 消费人类刚提交的反应，推进到下一决策点，再交给 advance() 跑 AI。
        if (NativeBridge.nativePoll(handle) == 1) return true
        return advance()
    }

    private fun aiAct(p: Int) {
        val obs = NativeBridge.nativeObs(handle, p, false)
        val mask = NativeBridge.nativeMask(handle, p, false)
        val action = decide(obs, mask)

        var kanTile = -1
        if (action == 42) {
            val cans = JSONObject(NativeBridge.nativeState(handle, p)).getJSONObject("cans")
            if (cans.getBoolean("can_ankan") || cans.getBoolean("can_kakan")) {
                kanTile = selectKan(p)
            }
        }
        NativeBridge.nativeAct(handle, p, action, kanTile)
    }

    /** 模型 + 反射 TTA + guard，返回动作下标（0-33 切牌 / 41 碰 / 42 杠 / 43 和 / 45 过）。 */
    private fun decide(obs: FloatArray, mask: FloatArray): Int {
        var q = reflectTta(obs, policy.logits(obs))
        applyMask(q, mask, allAction = true)
        var action = argmax(q)

        action = waitGuard(obs, action)
        action = ponGuard(obs, mask, action)
        action = fanGuard(obs, mask, action)
        return action
    }

    /** 杠的选牌：用 at_kan_select 观测在候选牌里取 argmax。 */
    private fun selectKan(p: Int): Int {
        val obs = NativeBridge.nativeObs(handle, p, true)
        val mask = NativeBridge.nativeMask(handle, p, true)
        var q = reflectTta(obs, policy.logits(obs))
        applyMask(q, mask, allAction = false)
        return argmax(q)
    }

    /** 对原局面与秩反射局面的 logits 平均（engine.py::_react_batch_reflection）。 */
    private fun reflectTta(obs: FloatArray, logits: FloatArray): FloatArray {
        val obsRefl = FloatArray(427 * 34)
        for (r in 0 until 427) {
            val base = r * 34
            for (c in 0 until 34) obsRefl[base + c] = obs[base + ObsLayout.REFLECT_PERM[c]]
        }
        val logitsRefl = policy.logits(obsRefl)
        val qBack = FloatArray(46)
        for (c in 0 until 34) qBack[ObsLayout.REFLECT_PERM[c]] = logitsRefl[c]
        for (c in 34 until 46) qBack[c] = logitsRefl[c]
        return FloatArray(46) { 0.5f * (logits[it] + qBack[it]) }
    }

    private fun applyMask(q: FloatArray, mask: FloatArray, allAction: Boolean) {
        val n = if (allAction) 46 else 34
        for (i in 0 until n) if (mask[i] == 0f) q[i] = Float.NEGATIVE_INFINITY
        if (!allAction) for (i in 34 until 46) q[i] = Float.NEGATIVE_INFINITY
    }

    private fun argmax(q: FloatArray): Int {
        var best = 0
        for (i in 1 until q.size) if (q[i] > q[best]) best = i
        return best
    }

    // ---- guards（与 engine.py 逐行对应） ----

    private fun waitGuard(obs: FloatArray, action: Int): Int {
        if (action >= 34) return action
        if (obs[ObsLayout.KAN_SELECT_ROW * 34] > 0.5f) return action
        var anyV2 = false
        var vt = 0
        for (t in 0 until 34) {
            if (obs[ObsLayout.V2_DISCARD_ROW * 34 + t] > 0f) {
                anyV2 = true
                vt = t
                break
            }
        }
        if (!anyV2) return action
        if (vt == action || obs[action] <= 0f) return action
        if (rint(obs[ObsLayout.SHANTEN_ROW * 34 + action] * 8f) != 1 ||
            rint(obs[ObsLayout.SHANTEN_ROW * 34 + vt] * 8f) != 1
        ) return action
        val diff = rint(
            (obs[ObsLayout.LIVE_WAITS_ROW * 34 + vt] - obs[ObsLayout.LIVE_WAITS_ROW * 34 + action]) * 84f
        )
        return if (diff >= 2) vt else action
    }

    private fun ponGuard(obs: FloatArray, mask: FloatArray, action: Int): Int {
        if (action != 45) return action
        if (mask[41] == 0f) return action

        val counts = IntArray(34) { t ->
            rint(obs[t] + obs[34 + t] + obs[68 + t] + obs[102 + t])
        }
        val total = counts.sum()
        val ln = 4 - max(0, 14 - total) / 3
        if (NativeBridge.nativeShanten(counts, ln) != 0) return action

        var p = 0
        for (t in 0 until 34) {
            if (obs[ObsLayout.PASS_TILE_ROW * 34 + t] > obs[ObsLayout.PASS_TILE_ROW * 34 + p]) p = t
        }
        if (counts[p] < 2) return action

        val seen = IntArray(34) { t -> rint(obs[ObsLayout.TILES_SEEN_ROW * 34 + t] * 4f) }
        val lw0 = liveWaits(counts, ln, seen)
        val h = counts.copyOf()
        h[p] -= 2
        var best = -1
        for (t in 0 until 34) {
            if (h[t] <= 0) continue
            val h2 = h.copyOf()
            h2[t] -= 1
            if (NativeBridge.nativeShanten(h2, ln - 1) != 0) continue
            val lw = liveWaits(h2, ln - 1, seen)
            if (lw > best) best = lw
        }
        return if (best >= 0 && best - lw0 >= 1) 41 else action
    }

    private fun liveWaits(c: IntArray, ln: Int, seen: IntArray): Int {
        var total = 0
        for (u in 0 until 34) {
            if (c[u] >= 4) continue
            val rem = 4 - seen[u]
            if (rem <= 0) continue
            c[u] += 1
            if (NativeBridge.nativeShanten(c, ln) == -1) total += rem
            c[u] -= 1
        }
        return total
    }

    private fun fanGuard(obs: FloatArray, mask: FloatArray, action: Int): Int {
        if (action >= 34) return action
        if (obs[ObsLayout.KAN_SELECT_ROW * 34] > 0.5f) return action

        val shanten = IntArray(34) { t -> rint(obs[ObsLayout.SHANTEN_ROW * 34 + t] * 8f) - 1 }
        val waits = IntArray(34) { t -> rint(obs[ObsLayout.LIVE_WAITS_ROW * 34 + t] * 84f) }
        val value = IntArray(34) { t -> rint(obs[ObsLayout.FAN_WAITS_ROW * 34 + t] * 336f) }

        if (shanten[action] != 0 || waits[action] <= 0) return action
        val valueA = value[action]
        val waitsA = waits[action]

        var best = -1
        var bestVal = 0
        for (t in 0 until 34) {
            if (mask[t] == 0f) continue
            if (obs[t] + obs[34 + t] + obs[68 + t] + obs[102 + t] <= 0f) continue
            if (shanten[t] != 0 || waits[t] <= 0) continue
            val ratio = value[t].toDouble() / max(waits[t], 1)
            if (ratio < valueA.toDouble() / waitsA + 0.5) continue
            if (value[t] <= 1.05 * valueA) continue
            if (value[t] > bestVal) {
                bestVal = value[t]
                best = t
            }
        }
        return if (best >= 0) best else action
    }
}

private fun rint(x: Float): Int = Math.rint(x.toDouble()).toInt()
